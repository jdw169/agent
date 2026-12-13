"""Planning in a helper process, with one forked child per stop pose.

The helper starts before rospy and before the controller threads, so it has a single
thread and forking from it is safe. It holds the roadmap. Each stop pose is planned in
its own child: the children run in parallel, a slow search is stopped by killing its
child (astar has no cancel hook), and every add_node or lazy edge check dies with the
child, so the helper's roadmap never grows and works for any set of avoided zones.
"""
import multiprocessing
import os
import threading
import time

import numpy as np

# The planning package may import matplotlib; the worker never draws, and with
# no display (ssh) a GUI backend prints "Unable to init server" / Gdk-CRITICAL.
os.environ.setdefault("MPLBACKEND", "Agg")

CTX = multiprocessing.get_context("fork")


def _plan_one(rm, problem, start, goal, lead, over, conn):
    import networkx as nx
    from planning import search
    try:
        goal = np.asarray(goal, float)
        pre = goal - lead * np.array([np.cos(goal[2]), np.sin(goal[2]), 0.0]) if lead > 0 else goal
        if lead > 0:
            # Straight from the lead-in point, through the stop pose, `over` m past it: the
            # controller stops finish_threshold short of its path's end, so the car stops near
            # the pose itself, still driving straight rather than turning onto an end point.
            end = goal + over * np.array([np.cos(goal[2]), np.sin(goal[2]), 0.0])
            t = np.linspace(0, 1, max(2, int((lead + over) / 0.05) + 1))[1:, None]
            tail = pre + t * (end - pre)
            if not problem.check_state_validity(np.vstack([pre, tail])).all():
                conn.send({"status": "goal_blocked"})
                return
        a = rm.add_node(np.asarray(start, float), is_start=True)
        b = rm.add_node(pre, is_start=False)
        path, _ = search.astar(rm, a, b)
        path = search.shortcut(rm, path)
        q = rm.compute_qpath(path)
        length = float(rm.compute_path_length(path))
        if lead > 0:
            q = np.vstack([q, tail])
            length += lead
        conn.send({"status": "ok", "path": q, "length": length})
    except nx.NetworkXNoPath:
        conn.send({"status": "no_path"})
    except ValueError as err:  # start or goal outside the plannable region
        conn.send({"status": "invalid", "detail": str(err)})
    except Exception as err:  # never leave the helper waiting
        conn.send({"status": "error", "detail": repr(err)})


def _boxed_in(problem, start, radius=1.0, reach=1.0):
    """True if the car can't make any short forward move: straight ahead, or a quarter
    turn left or right at the planner's turning radius. The car only drives forward, so
    then no plan can leave this pose and a person must move it."""
    x, y, th = start
    moves = []
    s = np.arange(0.05, reach + 1e-9, 0.05)
    moves.append(np.stack([x + s * np.cos(th), y + s * np.sin(th), np.full_like(s, th)], 1))
    a = np.arange(0.05, np.pi / 2 + 1e-9, 0.05)
    for side in (1, -1):
        cx, cy = x - side * radius * np.sin(th), y + side * radius * np.cos(th)
        h = th + side * a
        moves.append(np.stack([cx + side * radius * np.sin(h), cy - side * radius * np.cos(h), h], 1))
    return not any(problem.check_state_validity(m).all() for m in moves)


def _helper_main(layout, conn, parent_pid):
    from nav_msgs.msg import MapMetaData
    from planning.problems import SE2Problem
    from planning.roadmap import Roadmap
    from planning.samplers import samplers

    np.random.seed(0)
    perm = layout.base_region.copy()
    info = MapMetaData()
    info.resolution = layout.resolution
    info.height, info.width = perm.shape
    info.origin.position.x, info.origin.position.y = layout.origin
    info.origin.orientation.w = 1.0
    problem = SE2Problem(perm, map_info=info, check_resolution=0.1, curvature=0.9)
    t0 = time.time()
    rm = Roadmap(problem, samplers["halton"](problem.extents), layout.num_vertices,
                 layout.connection_radius, lazy=True)
    conn.send({"ready": True, "build_s": time.time() - t0})

    while True:
        # Not a daemon (daemons can't fork children), so leave if the node dies.
        while not conn.poll(1.0):
            if os.getppid() != parent_pid:
                return
        req = conn.recv()
        if req is None:
            return
        # Paint in place: SE2Problem holds a reference to this array.
        perm[:] = layout.base_region
        for z in req["zones"]:
            perm[layout.zone_masks[z]] = False
        start = np.asarray(req["start"], float)
        if not problem.check_state_validity(start[None, :])[0]:
            conn.send({"start_blocked": True, "results": {}})
            continue
        t_start = time.time()
        kids = {}
        for name, goal, lead in req["goals"]:
            parent_end, child_end = CTX.Pipe(duplex=False)
            p = CTX.Process(target=_plan_one, args=(rm, problem, start, goal, lead, req["over"], child_end),
                            daemon=True)
            p.start()
            child_end.close()
            kids[name] = (p, parent_end)
        results, deadline = {}, t_start + req["budget"]
        while len(results) < len(kids) and time.time() < deadline:
            for name, (p, c) in kids.items():
                if name not in results and c.poll(0.02):
                    try:
                        r = c.recv()
                    except EOFError:
                        r = {"status": "error", "detail": "planner child died"}
                    r["plan_s"] = time.time() - t_start
                    results[name] = r
                    if r["status"] == "ok":
                        grace = max(req["grace_min"], r["plan_s"])
                        deadline = min(deadline, time.time() + grace)
        for name, (p, c) in kids.items():
            if name not in results:
                results[name] = {"status": "timeout", "plan_s": time.time() - t_start}
            if p.is_alive():
                p.kill()
            p.join(1.0)
            c.close()
        boxed = (bool(results) and all(r["status"] == "no_path" for r in results.values())
                 and _boxed_in(problem, start))
        conn.send({"start_blocked": False, "boxed_in": boxed, "results": results})


class PlannerHelper(object):
    """Owns the helper process. Create it before rospy.init_node."""

    def __init__(self, layout):
        self.conn, child = CTX.Pipe()
        self.proc = CTX.Process(target=_helper_main, args=(layout, child, os.getpid()))
        self.proc.start()
        child.close()
        self.lock = threading.Lock()
        self.ready = None

    def wait_ready(self, timeout=120):
        if self.ready is None and self.conn.poll(timeout):
            self.ready = self.conn.recv()
        return self.ready

    def plan(self, start, goals, zones, budget, grace_min=3.0, lead=1.0, over=0.0):
        """goals: [(name, xyt)] or [(name, xyt, lead_in_m or None)]; None uses `lead`.
        Returns {"start_blocked", "boxed_in", "results": {name: {...}}}."""
        with self.lock:
            self.conn.send({"start": list(start), "goals": [(g[0], list(g[1]), lead if len(g) < 3 or g[2] is None else g[2]) for g in goals],
                            "zones": list(zones), "budget": budget, "grace_min": grace_min,
                            "lead": lead, "over": over})
            if not self.conn.poll(budget + 15):
                raise RuntimeError("planning helper didn't answer")
            return self.conn.recv()

    def close(self):
        try:
            self.conn.send(None)
        except (OSError, BrokenPipeError):
            pass
        self.proc.join(2)
        if self.proc.is_alive():
            self.proc.kill()
