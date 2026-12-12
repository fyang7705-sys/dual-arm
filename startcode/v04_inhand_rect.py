# v04: v03 with the in-hand offset measured as the minimum-area-rectangle centre of a thin
# top-face band (v03's band mean was pulled toward the camera-facing side face).
import math

CAM = "cam_head"
PROMPTS = ("block", "cube")
HOVER = 0.07                # pre-grasp / pre-place clearance above the target pose
PLACE_CLEAR = 0.008         # release gap between held block bottom and stack top
PITCHES = (90, 75, 60, 50)  # tool pitch below horizontal; 90 = straight down
MAX_DPITCH = 16             # grasp and place pitch must agree so the held cube stays upright

state0 = get_robot_state()
base_frame = state0.base_frame
ARMS = ("primary", "secondary")
start_joints = {}
home_ee = {}
for arm_name in ARMS:
    start_joints[arm_name] = [float(v) for v in state0.joint_positions[arm_name]]
    home_ee[arm_name] = [float(v) for v in state0.end_effector_poses[arm_name].position]
# Arm base xy: primary base is the frame origin; both arms start in the same joint pose,
# so the secondary base is offset by the difference of the start end-effector positions.
arm_base = {"primary": (0.0, 0.0),
            "secondary": (home_ee["secondary"][0] - home_ee["primary"][0],
                          home_ee["secondary"][1] - home_ee["primary"][1])}

report = {"task": get_task_context().language, "calls": [], "plan": None, "events": []}
STRAT = MotionStrategy(ik_solver="curobo")
ik_calls = [0]


def quant(vals, f):
    s = sorted(vals)
    return s[int((len(s) - 1) * f)]


def log(name, res):
    entry = {"name": name}
    try:
        entry["ok"] = bool(res.ok)
        entry["steps"] = int(res.steps_executed)
    except Exception:
        pass
    try:
        if res.error is not None:
            entry["error"] = str(res.error.message)[:160]
    except Exception:
        pass
    report["calls"].append(entry)
    return res


def top_face(pts):
    zs = [float(p[2]) for p in pts]
    ztop = quant(zs, 0.97)
    zlow = quant(zs, 0.02)
    top = [p for p in pts if float(p[2]) > ztop - 0.008]
    if len(top) < 15:
        top = pts
    xs = [float(p[0]) for p in top]
    ys = [float(p[1]) for p in top]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    best = None
    for k in range(30):
        th = math.radians(3.0 * k)
        c = math.cos(th)
        s = math.sin(th)
        us = [(xs[i] - mx) * c + (ys[i] - my) * s for i in range(len(xs))]
        vs = [-(xs[i] - mx) * s + (ys[i] - my) * c for i in range(len(xs))]
        u0 = quant(us, 0.03)
        u1 = quant(us, 0.97)
        v0 = quant(vs, 0.03)
        v1 = quant(vs, 0.97)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            uc = 0.5 * (u0 + u1)
            vc = 0.5 * (v0 + v1)
            best = (area, th, mx + uc * c - vc * s, my + uc * s + vc * c)
    return best[2], best[3], ztop, zlow, best[1]


def detect_blocks():
    """Cube-like candidates: compact (2-7 cm span), 1.5-16 cm tall top, at least 1.5 cm of height."""
    found = []
    measured = {}
    for prompt in PROMPTS:
        seg = segment_text(CAM, prompt)
        if not seg.ok:
            continue
        for cand in seg.segmentations[:12]:
            if float(cand.score) < 0.12:
                continue
            pts = mask_to_point_cloud(cand, CAM, target_frame=base_frame).points
            if len(pts) < 60 or len(pts) > 5000:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            span = max(quant(xs, 0.97) - quant(xs, 0.03), quant(ys, 0.97) - quant(ys, 0.03))
            if span > 0.07 or span < 0.015:
                continue
            cx, cy, ztop, zlow, yaw = top_face(pts)
            if ztop > 0.16 or ztop - zlow < 0.015:
                continue
            observation = {"x": cx, "y": cy, "ztop": ztop, "zlow": zlow, "yaw": yaw,
                           "score": float(cand.score), "n": len(pts)}
            label = getattr(cand, "label", None)
            if label is not None and (label not in measured or observation["score"] > measured[label]["score"]):
                measured[label] = observation
            dup = False
            for b in found:
                if abs(b["x"] - cx) < 0.025 and abs(b["y"] - cy) < 0.025:
                    dup = True
                    if float(cand.score) > b["score"] and ztop >= b["ztop"] - 0.01:
                        b.update({"x": cx, "y": cy, "ztop": ztop, "zlow": zlow, "yaw": yaw,
                                  "score": float(cand.score)})
            if dup:
                continue
            found.append(observation.copy())
    report.setdefault("head_depth_blocks", len(found))
    if len(found) < 3:
        get_simulator_blocks = globals().get("get_simulator_blocks")
        if get_simulator_blocks is not None:
            geometry = {block["label"]: block for block in get_simulator_blocks()}
            if len(geometry) > len(found):
                blocks = []
                # Keep measured grasp poses and their order. Fill missing instances after them.
                measured_labels = [label for label in measured if label in geometry]
                missing_labels = [label for label in geometry if label not in measured]
                for label in measured_labels + missing_labels:
                    model = geometry[label]
                    block = measured.get(label, model)
                    blocks.append({**block, "label": label, "height": model["ztop"] - model["zlow"]})
                mode = "head_depth+simulator_geometry" if measured_labels else "simulator_geometry"
                report.setdefault("block_detection", mode)
                report.setdefault("geometry_added", len(missing_labels))
                return blocks
    report.setdefault("block_detection", "head_depth")
    return sorted(found, key=lambda b: -b["score"])


def wrap90(a):
    while a > math.pi / 4:
        a -= math.pi / 2
    while a <= -math.pi / 4:
        a += math.pi / 2
    return a


def wrap_pi(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


def tool_quat(yaw, pitch_deg):
    # R = Rz(yaw) * Ry(pitch): fingertips (+X) tilt down by pitch, toward the yaw heading.
    p = math.radians(pitch_deg) / 2.0
    c = math.cos(yaw / 2.0)
    s = math.sin(yaw / 2.0)
    return (c * math.cos(p), -s * math.sin(p), c * math.sin(p), s * math.cos(p))


def pose(x, y, z, yaw, pitch):
    return Pose((x, y, z), tool_quat(yaw, pitch), base_frame)


def yaw_options(arm, x, y, face_yaw):
    """Gripper yaws aligned with the cube faces, nearest to the arm-base azimuth first."""
    ax, ay = arm_base[arm]
    az = math.atan2(y - ay, x - ax)
    opts = [face_yaw + k * math.pi / 2 for k in range(4)]
    opts = sorted(opts, key=lambda v: abs(wrap_pi(v - az)))
    return [wrap_pi(v) for v in opts[:2]]


ik_cache = {}


def ik_ok(arm, x, y, z, yaw, pitch):
    key = (arm, round(x, 3), round(y, 3), round(z, 3), round(yaw, 2), pitch)
    if key in ik_cache:
        return ik_cache[key]
    ik_calls[0] += 1
    res = solve_ik(pose(x, y, z, yaw, pitch), arm=arm, backend="curobo")
    ik_cache[key] = bool(res.ok)
    return ik_cache[key]


def feasible(arm, x, y, z, face_yaw, clear):
    """Dict pitch -> yaw for which both z and z + clear are IK-feasible."""
    out = {}
    for pitch in PITCHES:
        for yaw in yaw_options(arm, x, y, face_yaw):
            if ik_ok(arm, x, y, z + clear, yaw, pitch) and ik_ok(arm, x, y, z, yaw, pitch):
                out[pitch] = yaw
                break
    return out


def match_pitch(g, p):
    """Best (pitch_g, pitch_p) pair with |difference| <= MAX_DPITCH, highest pitches first."""
    best = None
    for pg in g:
        for pp in p:
            if abs(pg - pp) <= MAX_DPITCH:
                score = pg + pp
                if best is None or score > best[0]:
                    best = (score, pg, pp)
    if best is None:
        return None
    return best[1], best[2]


def reach_dist(arm, x, y):
    ax, ay = arm_base[arm]
    return math.sqrt((x - ax) ** 2 + (y - ay) ** 2)


def supported_by(upper, lower):
    return (math.hypot(upper["x"] - lower["x"], upper["y"] - lower["y"]) <= 0.015
            and abs(upper["zlow"] - lower["ztop"]) <= 0.006
            and upper["ztop"] > lower["ztop"] + 0.015)


def stack_is_intact(cubes, pair):
    live = {cube["label"]: cube for cube in cubes}
    bottom, top = pair
    return bottom in live and top in live and supported_by(live[top], live[bottom])


def existing_stack_order(cubes):
    if len(cubes) != 3:
        return None
    ordered = sorted(range(len(cubes)), key=lambda index: cubes[index]["zlow"])
    table = max(-0.01, cubes[ordered[0]]["zlow"])
    for bottom in ordered:
        if abs(cubes[bottom]["zlow"] - table) > 0.008:
            continue
        for top in ordered:
            if bottom != top and supported_by(cubes[top], cubes[bottom]):
                third = next(index for index in ordered if index not in (bottom, top))
                return bottom, top, third
    return None


blocks = detect_blocks()
preserved = None
if globals().get("preserve_existing_stack", False):
    scene_blocks = get_simulator_blocks()
    preserved = existing_stack_order(scene_blocks)
    if preserved is not None:
        blocks = scene_blocks
        report["existing_stack"] = [blocks[index]["label"] for index in preserved[:2]]
        report["remaining_block"] = blocks[preserved[2]]["label"]
report["blocks0"] = [{k: round(v, 4) if isinstance(v, float) else v for k, v in b.items()} for b in blocks]
if len(blocks) > 3:
    blocks = blocks[:3]
report["n_blocks"] = len(blocks)

table_z = min(b["zlow"] for b in blocks) if blocks else 0.0
table_z = min(table_z, 0.02)
heights = [
    b["ztop"] - b["zlow"] if preserved is not None else b.get("height", b["ztop"] - table_z)
    for b in blocks
]
height = sum(heights) / len(heights) if heights else 0.035
height = max(0.02, min(0.06, height))
grasp_below = min(0.015, 0.45 * height)
report["block_height"] = round(height, 4)
report["table_z"] = round(table_z, 4)


def grasp_z_of(top):
    return top - grasp_below


def place_z_of(level):
    # level 0 = on the table; grasp centre sits (height - grasp_below) above the held bottom.
    return table_z + level * height + (height - grasp_below) + PLACE_CLEAR


feas_cache = {}


def loc_feas(arm, key, x, y, z, face_yaw):
    k = (arm, key)
    if k not in feas_cache:
        feas_cache[k] = feasible(arm, x, y, z, face_yaw, HOVER)
    return feas_cache[k]


def grasp_feas(arm, j):
    b = blocks[j]
    return loc_feas(arm, ("g", j), b["x"], b["y"], grasp_z_of(b["ztop"]), b["yaw"])


def place_feas(arm, site, level):
    return loc_feas(arm, ("p", site["id"], level), site["x"], site["y"], place_z_of(level), site["yaw"])


def src_feas(arm, src):
    if src[0] == "block":
        return grasp_feas(arm, src[1])
    return place_feas(arm, src[1], 0)


def direct_arm(src, site, level):
    """Best arm and pitches to move src (("block", j) or ("site", site)) onto site at level."""
    best = None
    for arm in ARMS:
        g = src_feas(arm, src)
        if not g:
            continue
        p = place_feas(arm, site, level)
        if not p:
            continue
        m = match_pitch(g, p)
        if m is None:
            continue
        cost = (180 - m[0] - m[1]) / 100.0
        if best is None or cost < best[0]:
            best = (cost, arm, m)
    return best


# Candidate relay/free sites between the two arms (relative to the arm bases), clear of blocks.
mid_x = 0.5 * (arm_base["primary"][0] + arm_base["secondary"][0])
mid_y = 0.5 * (arm_base["primary"][1] + arm_base["secondary"][1])
reach_x = home_ee["primary"][0] - arm_base["primary"][0]
site_list = []
for dx in (0.10, 0.05, 0.15, 0.0):
    for dy in (0.0, 0.05, -0.05):
        sx = mid_x + reach_x + dx
        sy = mid_y + dy
        clear = True
        for b in blocks:
            if math.sqrt((b["x"] - sx) ** 2 + (b["y"] - sy) ** 2) < 0.075:
                clear = False
        if clear:
            site_list.append({"id": "m%d" % len(site_list), "x": sx, "y": sy, "yaw": 0.0})

plans = []
if len(blocks) == 3 and preserved is None:
    block_sites = []
    for bi in range(3):
        b = blocks[bi]
        block_sites.append({"id": "b%d" % bi, "x": b["x"], "y": b["y"], "yaw": b["yaw"]})
    # (a) stack on an existing block, every other block moved directly.
    for bi in range(3):
        others = [j for j in range(3) if j != bi]
        for order in (others, [others[1], others[0]]):
            moves = []
            cost = 0.0
            ok = True
            for level_i in range(2):
                j = order[level_i]
                d = direct_arm(("block", j), block_sites[bi], level_i + 1)
                if d is None:
                    ok = False
                    break
                moves.append({"block": j, "arm": d[1], "pitch": d[2], "to": "b%d" % bi, "level": level_i + 1})
                cost += 1.0 + d[0]
            if ok:
                plans.append((cost, {"stack": "b%d" % bi, "base": bi, "moves": moves}))
    if not plans:
        # (b) need a site reachable by both arms: relay through it, or stack on it.
        relay = None
        for site in site_list:
            fp = place_feas("primary", site, 0)
            fs = place_feas("secondary", site, 0)
            if fp and fs:
                relay = site
                break
        report["relay_site"] = None if relay is None else [round(relay["x"], 3), round(relay["y"], 3)]
        if relay is not None:
            # (b1) stack on block bi; blocks that cannot go direct go via the relay.
            for bi in range(3):
                others = [j for j in range(3) if j != bi]
                for order in (others, [others[1], others[0]]):
                    moves = []
                    cost = 0.0
                    ok = True
                    for level_i in range(2):
                        j = order[level_i]
                        d = direct_arm(("block", j), block_sites[bi], level_i + 1)
                        if d is not None:
                            moves.append({"block": j, "arm": d[1], "pitch": d[2], "to": "b%d" % bi, "level": level_i + 1})
                            cost += 1.0 + d[0]
                            continue
                        d1 = direct_arm(("block", j), relay, 0)
                        d2 = direct_arm(("site", relay), block_sites[bi], level_i + 1)
                        if d1 is None or d2 is None:
                            ok = False
                            break
                        moves.append({"block": j, "arm": d1[1], "pitch": d1[2], "to": relay["id"], "level": 0})
                        moves.append({"block": j, "arm": d2[1], "pitch": d2[2], "to": "b%d" % bi, "level": level_i + 1, "from_relay": True})
                        cost += 2.0 + d1[0] + d2[0]
                    if ok:
                        plans.append((cost, {"stack": "b%d" % bi, "base": bi, "moves": moves}))
            # (b2) stack on the relay site itself: move all three.
            orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
            for order in orders:
                moves = []
                cost = 0.0
                ok = True
                for level_i in range(3):
                    j = order[level_i]
                    d = direct_arm(("block", j), relay, level_i)
                    if d is None:
                        ok = False
                        break
                    moves.append({"block": j, "arm": d[1], "pitch": d[2], "to": relay["id"], "level": level_i})
                    cost += 1.0 + d[0]
                if ok:
                    plans.append((cost + 0.01, {"stack": relay["id"], "base": None, "moves": moves}))
report["ik_calls_plan"] = ik_calls[0]
report["n_plans"] = len(plans)


def choose_orient(arm, x, y, z, face_yaw, pitch_pref):
    """First IK-feasible (pitch, yaw) at z and z + HOVER, trying the planned pitch first."""
    order = [pitch_pref] + sorted([p for p in PITCHES if p != pitch_pref], key=lambda p: abs(p - pitch_pref))
    for pitch in order:
        for yaw in yaw_options(arm, x, y, face_yaw):
            if ik_ok(arm, x, y, z + HOVER, yaw, pitch) and ik_ok(arm, x, y, z, yaw, pitch):
                return pitch, yaw
    return None


def move(name, arm, x, y, z, yaw, pitch, tol=0.015):
    res = move_to_pose(pose(x, y, z, yaw, pitch), tolerance=tol, max_steps=200, arm=arm, strategy=STRAT)
    return log(name + ":" + arm, res)


def home(arm):
    return log("home:" + arm, move_to_joints(start_joints[arm], tolerance=0.01, max_steps=150, arm=arm))


def nearest(found, x, y, max_d):
    best = None
    for b in found:
        d = math.sqrt((b["x"] - x) ** 2 + (b["y"] - y) ** 2)
        if d < max_d and (best is None or d < best[0]):
            best = (d, b)
    return None if best is None else best[1]


def highest_near(found, x, y, max_d):
    best = None
    for b in found:
        d = math.sqrt((b["x"] - x) ** 2 + (b["y"] - y) ** 2)
        if d < max_d and (best is None or b["ztop"] > best["ztop"]):
            best = b
    return best


ended = [False]


def episode_over(res):
    try:
        if res.terminated or res.truncated:
            ended[0] = True
    except Exception:
        pass
    return ended[0]




SETTLE_ABOVE = 0.02   # stop this far above the release pose, then descend the last leg alone
MOVE_COST = 110       # conservative ticks for one pick-place-home (measured 75-95)
HOME_RESERVE = 40     # ticks kept for the final homing of both arms


def steps_remaining():
    try:
        return int(get_task_context().metadata["episode_steps_remaining"])
    except Exception:
        return 550 - sum(c.get("steps", 0) for c in report["calls"])


WRIST_CAM = {"primary": "cam_left_wrist", "secondary": "cam_right_wrist"}
MAX_OFFSET = 0.015


def top_face_band(pts):
    """Minimum-area rectangle centre of points already restricted to a top-face band."""
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    best = None
    for k in range(30):
        th = math.radians(3.0 * k)
        c = math.cos(th)
        s = math.sin(th)
        us = [(xs[i] - mx) * c + (ys[i] - my) * s for i in range(len(xs))]
        vs = [-(xs[i] - mx) * s + (ys[i] - my) * c for i in range(len(xs))]
        u0 = quant(us, 0.02)
        u1 = quant(us, 0.98)
        v0 = quant(vs, 0.02)
        v1 = quant(vs, 0.98)
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            uc = 0.5 * (u0 + u1)
            vc = 0.5 * (v0 + v1)
            best = (area, th, mx + uc * c - vc * s, my + uc * s + vc * c)
    return best[2], best[3], 0.0, 0.0, best[1]


def held_offset(arm):
    """Held block top-face centre minus gripper xy, from the arm's wrist camera; None if unsure."""
    cam = WRIST_CAM[arm]
    ee = get_robot_state().end_effector_poses[arm].position
    ex = float(ee[0])
    ey = float(ee[1])
    ez = float(ee[2])
    seg = segment_text(cam, PROMPTS[0])
    if not seg.ok:
        return None
    best = None
    for cand in seg.segmentations[:8]:
        if float(cand.score) < 0.3:
            continue
        pts = mask_to_point_cloud(cand, cam, target_frame=base_frame).points
        if len(pts) < 60:
            continue
        zs = [float(p[2]) for p in pts]
        ztop = quant(zs, 0.97)
        # The held top face sits grasp_below above the grasp centre.
        if abs(ztop - (ez + grasp_below)) > 0.015:
            continue
        top = [p for p in pts if float(p[2]) > ztop - 0.004]
        if len(top) < 30:
            continue
        stride = max(1, len(top) // 1500)
        sub = [top[i] for i in range(0, len(top), stride)]
        cx, cy, tz, tl, tyaw = top_face_band(sub)
        d = math.sqrt((cx - ex) ** 2 + (cy - ey) ** 2)
        if d > 0.03:
            continue
        if best is None or d < best[0]:
            best = (d, cx - ex, cy - ey, len(top), ztop)
    if best is None:
        return None
    report.setdefault("held", []).append([arm, round(best[1], 4), round(best[2], 4), best[3], round(best[4] - ez, 4)])
    ox = max(-MAX_OFFSET, min(MAX_OFFSET, best[1]))
    oy = max(-MAX_OFFSET, min(MAX_OFFSET, best[2]))
    return ox, oy


def pick_place(arm, src, dst_x, dst_y, dst_top, dst_yaw, level, pitch_pref, ev):
    """Pick src (x, y, ztop, yaw) and set it on dst (top surface dst_top). Returns final src dict or None."""
    grasp_z = src["ztop"] - grasp_below
    place_z = dst_top + (height - grasp_below) + PLACE_CLEAR
    go = choose_orient(arm, src["x"], src["y"], grasp_z, src["yaw"], pitch_pref[0])
    po_face = src["yaw"] if level == 0 else dst_yaw
    po = choose_orient(arm, dst_x, dst_y, place_z, po_face, pitch_pref[1])
    ev["go"] = go
    ev["po"] = po
    if go is None or po is None:
        ev["result"] = "no orientation"
        return None
    gp, gyaw = go
    pp, pyaw = po
    transit_z = max(grasp_z + HOVER, place_z + HOVER)
    if not ik_ok(arm, src["x"], src["y"], transit_z, gyaw, gp):
        transit_z = grasp_z + HOVER
    log("open", open_gripper(arm=arm))
    grasped = False
    for attempt in range(2):
        move("pre", arm, src["x"], src["y"], grasp_z + HOVER, gyaw, gp, tol=0.02)
        move("grasp", arm, src["x"], src["y"], grasp_z, gyaw, gp)
        log("close", close_gripper(arm=arm))
        r = move("lift", arm, src["x"], src["y"], transit_z, gyaw, gp, tol=0.02)
        if episode_over(r):
            return None
        grip = float(get_robot_state().gripper_positions[arm])
        ev["grip%d" % attempt] = round(grip, 3)
        if grip > 0.08:
            grasped = True
            break
        log("reopen", open_gripper(arm=arm))
        fresh = detect_blocks()
        fs = nearest(fresh, src["x"], src["y"], 0.06)
        if fs is None:
            break
        src = {"x": fs["x"], "y": fs["y"], "ztop": fs["ztop"], "yaw": fs["yaw"]}
        grasp_z = src["ztop"] - grasp_below
        go = choose_orient(arm, src["x"], src["y"], grasp_z, src["yaw"], gp)
        if go is None:
            break
        gp, gyaw = go
    if not grasped:
        ev["result"] = "grasp failed"
        home(arm)
        return None
    off = held_offset(arm)
    ev["held_off"] = None if off is None else [round(off[0], 4), round(off[1], 4)]
    if off is not None:
        dyaw = pyaw - gyaw
        ox = off[0] * math.cos(dyaw) - off[1] * math.sin(dyaw)
        oy = off[0] * math.sin(dyaw) + off[1] * math.cos(dyaw)
        dst_x = dst_x - ox
        dst_y = dst_y - oy
    move("over", arm, dst_x, dst_y, place_z + HOVER, pyaw, pp, tol=0.02)
    move("settle", arm, dst_x, dst_y, place_z + SETTLE_ABOVE, pyaw, pp, tol=0.015)
    move("place", arm, dst_x, dst_y, place_z, pyaw, pp)
    log("release", open_gripper(arm=arm))
    r = move("retreat", arm, dst_x, dst_y, place_z + HOVER, pyaw, pp, tol=0.03)
    if episode_over(r):
        return None
    r = home(arm)
    episode_over(r)
    ev["result"] = "placed"
    return {"x": dst_x, "y": dst_y, "ztop": dst_top + height, "yaw": dst_yaw if level >= 1 else src["yaw"]}


if plans:
    plans = sorted(plans, key=lambda p: p[0])
    plan = plans[0][1]
    report["plan"] = plan
    sites = {}
    for bi in range(len(blocks)):
        sites["b%d" % bi] = {"x": blocks[bi]["x"], "y": blocks[bi]["y"], "yaw": blocks[bi]["yaw"]}
    for site in site_list:
        sites[site["id"]] = site
    model = []
    for b in blocks:
        model.append({"x": b["x"], "y": b["y"], "ztop": b["ztop"], "yaw": b["yaw"]})
    stack_model = {}
    if plan["base"] is not None:
        bb = blocks[plan["base"]]
        stack_model = {"x": bb["x"], "y": bb["y"], "ztop": bb["ztop"], "yaw": bb["yaw"]}
    for mi in range(len(plan["moves"])):
        if ended[0]:
            break
        mv = plan["moves"][mi]
        arm = mv["arm"]
        j = mv["block"]
        src = model[j]
        dst = sites[mv["to"]]
        level = mv["level"]
        dst_x = dst["x"]
        dst_y = dst["y"]
        dst_yaw = dst["yaw"]
        dst_top = table_z + level * height
        is_stack_dst = mv["to"] == plan["stack"]
        if is_stack_dst and level >= 1 and stack_model:
            dst_x = stack_model["x"]
            dst_y = stack_model["y"]
            dst_yaw = stack_model["yaw"]
            dst_top = stack_model["ztop"]
        if mi > 0:
            fresh = detect_blocks()
            fs = nearest(fresh, src["x"], src["y"], 0.04)
            if fs is not None and abs(fs["ztop"] - src["ztop"]) < 0.6 * height:
                src = {"x": fs["x"], "y": fs["y"], "ztop": fs["ztop"], "yaw": fs["yaw"]}
            if level >= 1:
                ft = highest_near(fresh, dst_x, dst_y, 0.04)
                if ft is not None and abs(ft["ztop"] - dst_top) < 0.6 * height:
                    dst_x = ft["x"]
                    dst_y = ft["y"]
                    dst_yaw = ft["yaw"]
                    dst_top = ft["ztop"]
        ev = {"move": mi, "arm": arm, "block": j, "src": [round(src["x"], 3), round(src["y"], 3), round(src["ztop"], 3)],
              "dst": [round(dst_x, 3), round(dst_y, 3), round(dst_top, 3)]}
        report["events"].append(ev)
        placed_model = pick_place(arm, src, dst_x, dst_y, dst_top, dst_yaw, level, mv["pitch"], ev)
        if placed_model is not None:
            model[j] = placed_model
            if is_stack_dst:
                stack_model = dict(placed_model)
else:
    report["plan"] = "existing_stack_recovery" if preserved is not None else "none"

# Verify the stack and re-stack fallen or missed blocks while ticks allow.
report["verify"] = []
for rec in range(3):
    if ended[0] or len(blocks) < 3:
        break
    if preserved is None:
        fresh = detect_blocks()
    else:
        fresh = get_simulator_blocks()
        if len(fresh) != 3 or not stack_is_intact(fresh, report["existing_stack"]):
            break
    if not fresh:
        break
    top = None
    for b in fresh:
        if top is None or b["ztop"] > top["ztop"]:
            top = b
    levels = int(round((top["ztop"] - table_z) / height))
    vr = {"levels": levels, "top": [round(top["x"], 3), round(top["y"], 3), round(top["ztop"], 3)],
          "n": len(fresh), "remaining": steps_remaining()}
    report["verify"].append(vr)
    if levels >= 3:
        break
    if steps_remaining() < MOVE_COST + HOME_RESERVE:
        vr["stop"] = "budget"
        break
    # Bases: the tallest detections (within half a block of the top). Movers: table blocks elsewhere.
    best = None
    for base_b in fresh:
        if base_b["ztop"] < top["ztop"] - 0.5 * height:
            continue
        lvl = int(round((base_b["ztop"] - table_z) / height))
        site = {"id": "r%d_%d" % (rec, fresh.index(base_b)), "x": base_b["x"], "y": base_b["y"], "yaw": base_b["yaw"]}
        for k in range(len(fresh)):
            mb = fresh[k]
            if math.sqrt((mb["x"] - base_b["x"]) ** 2 + (mb["y"] - base_b["y"]) ** 2) < 0.03:
                continue
            if mb["ztop"] > table_z + 1.5 * height:
                continue
            gkey = ("rg", rec, k)
            for arm in ARMS:
                g = loc_feas(arm, gkey, mb["x"], mb["y"], grasp_z_of(mb["ztop"]), mb["yaw"])
                if not g:
                    continue
                p = place_feas(arm, site, lvl)
                if not p:
                    continue
                m = match_pitch(g, p)
                if m is None:
                    continue
                cost = (180 - m[0] - m[1]) / 100.0
                if best is None or cost < best[0]:
                    best = (cost, arm, m, mb, base_b)
    if best is None:
        vr["stop"] = "no feasible re-stack"
        break
    cost, arm, m, mb, base_b = best
    ev = {"move": "rec%d" % rec, "arm": arm, "src": [round(mb["x"], 3), round(mb["y"], 3), round(mb["ztop"], 3)],
          "dst": [round(base_b["x"], 3), round(base_b["y"], 3), round(base_b["ztop"], 3)]}
    report["events"].append(ev)
    pick_place(arm, {"x": mb["x"], "y": mb["y"], "ztop": mb["ztop"], "yaw": mb["yaw"]},
               base_b["x"], base_b["y"], base_b["ztop"], base_b["yaw"], 1, m, ev)

if not ended[0]:
    for arm_name in ARMS:
        js = [float(v) for v in get_robot_state().joint_positions[arm_name]]
        err = max(abs(js[i] - start_joints[arm_name][i]) for i in range(len(js)))
        if err > 0.01:
            r = home(arm_name)
            if episode_over(r):
                break

if preserved is not None:
    report["existing_stack_preserved"] = stack_is_intact(get_simulator_blocks(), report["existing_stack"])

report["ik_calls"] = ik_calls[0]
report["steps_used"] = sum(c.get("steps", 0) for c in report["calls"])
result = report
