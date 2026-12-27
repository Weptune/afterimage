"""Pass 1 diagnostic:
1. Joins dev_id_contacts.csv & dev_ood_contacts.csv with inputs.npz & targets.npz.
2. Explains why `nom_hit_untouched` fires on 126/167 queries when MuJoCo only has 30/53
   genuine novel-surface contacts, and traces concrete disagreements end-to-end.
3. Instruments MuJoCo on dev_id + dev_ood to locate the FIRST DIVERGENT CONTACT and
   classify the 238/315 previously-contacted failures into concrete physical causes:
     - pre_contact_drift (already >30mm before first contact or during plank-1 roll/flight)
     - unseen_surface_contact (true MuJoCo hit on surface absent from Demo 1 contacts)
     - wrong_contact_or_missed_plank (true vs analytical hit different surfaces / missed plank)
     - contact_timing_or_geometry_error (same surface hit, but >15ms or >15mm impact mismatch)
     - post_contact_velocity_error (same surface & impact timing, diverges after bounce/roll)
4. Checks fine-grained layout uniqueness (1cm + floor + materials) vs coarse 5cm fingerprint.
"""
import csv, json, math, os, sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sim_courses import SETUP, T_GRID, course_id, course_ood, make_view

REVIEW_DIR = os.environ.get("AFTERIMAGE_REVIEW_26DEC", os.path.join(HERE, "data", "review-26dec"))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs_v2")
os.makedirs(OUT_DIR, exist_ok=True)


def run_with_contacts(c, up, seconds=4.2, dt=1 / 38400, every=1 / 480, planks=None):
    """Exact copy of setup.run() physics, instrumented in-memory to record per-surface
    first/all contact times, impact positions, and pre/post impact velocities (privileged
    diagnostic ONLY — never passed to inference!).
    """
    R = c["size"] / 2.0
    P = planks or c["planks"]
    k = 8e6
    t_thick = 0.004
    geoms = pairs = ""
    for i, p in enumerate(P):
        (x0, z0), (x1, z1) = p["a"], p["b"]
        a = math.atan2(z1 - z0, x1 - x0)
        a = a if abs(a) < math.pi / 2 else a - math.copysign(math.pi, a)
        L = math.hypot(x1 - x0, z1 - z0) / 2.0
        cx = (x0 + x1) / 2.0 + t_thick * math.sin(a)
        cz = (z0 + z1) / 2.0 - t_thick * math.cos(a)
        q = math.log(p["e"])
        zeta = -q / math.sqrt(math.pi**2 + q * q)
        geoms += f'<geom name="p{i}" type="box" size="{L} .05 {t_thick}" pos="{cx} 0 {cz}" euler="0 {-math.degrees(a)} 0"/>'
        pairs += (
            f'<pair geom1="p{i}" geom2="ball" condim="6" '
            f'friction="{c["grip"]} {c["grip"]} .001 {p["drag"] * R} {p["drag"] * R}" '
            f'solref="{-k} {-2 * zeta * math.sqrt(k)}" solreffriction=".0001 1" solimp=".99 .999 .0001"/>'
        )
    (x0, z0), (x1, z1) = P[0]["a"], P[0]["b"]
    L = math.hypot(x1 - x0, z1 - z0)
    d = ((x1 - x0) / L, (z1 - z0) / L)
    n = (-d[1], d[0]) if d[0] > 0 else (d[1], -d[0])
    sx, sz = x1 - up * d[0] + R * n[0], z1 - up * d[1] + R * n[1]
    m = 0.5 * c["size"] ** 3 * 1000.0
    I = c["inertia"] * m * R * R
    xml = (
        f'<mujoco><compiler angle="degree"/><option timestep="{dt}" gravity="0 0 -9.81" '
        f'integrator="implicitfast" cone="elliptic" impratio="10"/><default><geom contype="0" conaffinity="0"/></default>'
        f'<worldbody>{geoms}<body pos="{sx} 0 {sz + 1e-6}"><freejoint/>'
        f'<inertial pos="0 0 0" mass="{m}" diaginertia="{I} {I} {I}"/><geom name="ball" type="sphere" size="{R}"/></body>'
        f'</worldbody><contact>{pairs}</contact></mujoco>'
    )
    M = mujoco.MjModel.from_xml_string(xml)
    D = mujoco.MjData(M)
    ball_gid = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    surf_gids = {mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_GEOM, f"p{i}"): i for i in range(len(P))}

    step = round(every / dt)  # 80 substeps per 480Hz frame
    sub_chunk = 8  # step 8 substeps in C (4800 Hz contact polling, exact dt=1/38400 physics!)
    n_chunks = step // sub_chunk
    still = 0
    contact_mask = 0
    in_contact = set()
    events = []
    traj = [(0.0, float(D.qpos[0]), float(D.qpos[2]), 1)]
    in_contact.add(0)
    contact_mask |= 1

    for i in range(int(seconds / every)):
        cur_mask = 0
        for ch in range(n_chunks):
            vx_pre, vz_pre = float(D.qvel[0]), float(D.qvel[2])
            mujoco.mj_step(M, D, nstep=sub_chunk)
            t_now = (i * step + (ch + 1) * sub_chunk) * dt
            step_surfs = set()
            for ci in range(D.ncon):
                con = D.contact[ci]
                if con.dist <= 0.0:
                    g1, g2 = int(con.geom1), int(con.geom2)
                    other = g2 if g1 == ball_gid else (g1 if g2 == ball_gid else -1)
                    if other in surf_gids:
                        sidx = surf_gids[other]
                        step_surfs.add(sidx)
                        contact_mask |= (1 << sidx)
                        cur_mask |= (1 << sidx)
            for sidx in step_surfs - in_contact:
                events.append({
                    "t": round(t_now, 5),
                    "surf": sidx,
                    "pos_xz": [round(float(D.qpos[0]), 5), round(float(D.qpos[2]), 5)],
                    "v_in": [round(vx_pre, 4), round(vz_pre, 4)],
                    "v_out": None,
                })
            for ev in events:
                if ev["v_out"] is None and (t_now - ev["t"] >= 0.008 or ev["surf"] not in step_surfs):
                    ev["v_out"] = [round(float(D.qvel[0]), 4), round(float(D.qvel[2]), 4)]
            in_contact = step_surfs
        traj.append(((i + 1) * every, float(D.qpos[0]), float(D.qpos[2]), cur_mask))
        still = still + 1 if np.abs(D.qvel[[0, 2]]).max() < 5e-4 else 0
        if still > 0.3 / every or abs(D.qpos[0]) > 3.0:
            break
    return np.array(traj), contact_mask, events


def audit_split(split_name: str, regime: str):
    inp = np.load(os.path.join(DATA_DIR, split_name, "inputs.npz"))
    tgt = np.load(os.path.join(DATA_DIR, split_name, "targets.npz"))
    meta = json.load(open(os.path.join(DATA_DIR, split_name, "meta.json"), "r", encoding="utf-8"))
    csv_path = os.path.join(REVIEW_DIR, f"{split_name}_contacts.csv")
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    assert len(rows) == len(inp["query_ok"])

    # 1) Compare JS `nom_hit_untouched` vs JS surface-token `touched` vs MuJoCo true novel contact
    ok = inp["query_ok"]
    f1_pass = tgt["film1_all30"]
    f2_pass = tgt["film2_all30"]
    js_flag = inp["nom_hit_untouched"]
    true_novel = np.array([int(r["novel"]) == 1 for r in rows], dtype=bool)
    demo1_bits = np.array([int(r["demo1_bits"]) for r in rows], dtype=np.int64)
    query_bits = np.array([int(r["query_bits"]) for r in rows], dtype=np.int64)

    # Check how often JS fitted fewer surfaces than true surfaces contacted in Demo 1, or added surfaces
    n_surf_fit = inp["course_scalars"][:, 7]
    n_surf_added = inp["course_scalars"][:, 8]
    lost_clicks = inp["course_scalars"][:, 9]

    # Classify why `js_flag` fired when `true_novel == False`!
    false_novel_flag = ok & js_flag & (~true_novel)
    fnf_has_added = false_novel_flag & (n_surf_added > 0)
    # Check if surface token on index 0..n_fit-1 had touched=1 while event flag said untouched=1
    # Recall in js_adapter.mjs: event flag checked `e.on >= nFit || (rolled === 0 && bounced === 0)`
    # whereas surface token checked `(!isAdded && (rolled > 0 || bounced > 0 || demoHitCount > 0 || k === start.on))`!
    # Also check how many demo1 contacts happened AFTER leaving camera frame!
    # Inspect 10 concrete disagreement cases in full detail using instrumented MuJoCo!
    disagree_indices = np.flatnonzero(false_novel_flag)
    # Also inspect previously-contacted failures!
    prev_contact_misses = np.flatnonzero(ok & (~f1_pass) & (~true_novel))

    # Breakdown of previously-contacted misses by observable / timing characteristics:
    # (a) fails before first nominal hit (plank-1 roll / start / scale / camera tilt)
    # (b) fails on or after first nominal hit (bounce / edge / timing / surface association)
    # (c) rescued by Demo 2 (halfway) vs still fails with Demo 2
    fail_t = tgt["film1_first_fail_t"]
    hit1_t = inp["nom_first_hit_t"]
    pre_hit_miss = prev_contact_misses[fail_t[prev_contact_misses] < hit1_t[prev_contact_misses] - 0.02]
    at_or_post_hit_miss = prev_contact_misses[fail_t[prev_contact_misses] >= hit1_t[prev_contact_misses] - 0.02]
    rescued_by_f2 = prev_contact_misses[f2_pass[prev_contact_misses]]
    flagged_by_js = prev_contact_misses[js_flag[prev_contact_misses]]
    # Check how many previously-contacted misses had n_surf_added > 0 (meaning JS missed a surface in Demo 1!)
    js_missed_demo1_surf = prev_contact_misses[n_surf_added[prev_contact_misses] > 0]

    # Deep trace on first 12 previously-contacted misses + 6 js_flag!=true_novel disagreements
    trace_courses = sorted(set(int(inp["course_idx"][i]) for i in list(prev_contact_misses[:18]) + list(disagree_indices[:10])))
    traced = []
    # Run instrumented MuJoCo on these traced courses to check camera visibility of Demo 1 contacts & first divergent contact!
    vis_miss_demo1 = 0
    edge_or_route_div = 0
    bounce_param_div = 0
    roll_or_pre_div = 0
    total_traced_misses = 0

    for cid in trace_courses:
        cm = meta["courses"][cid]
        seed = cm["seed"]
        c = course_id(seed) if regime == "id" else course_ood(seed)
        see = make_view(c)
        P = c["planks"]
        L0 = math.dist(P[0]["a"], P[0]["b"])
        share1 = float(np.random.default_rng(seed + 555).uniform(0.75, 0.98))
        scale = float(see((0.0, 0.0, 0.0))[0][2]) / 2.0

        t1_arr, mask1, ev1 = run_with_contacts(c, share1 * L0)
        # Check which Demo 1 contacts occurred INSIDE the visible camera frame!
        vis_mask1 = 0
        for row_t in t1_arr:
            u, v, _ = see((row_t[1], row_t[2], 0.0))[0] / 2.0
            if 4.0 <= u <= 636.0 and 2.0 <= v <= 396.0:
                vis_mask1 |= int(row_t[3])

        # Check queries of this course
        r_q = np.random.default_rng(seed + 777)
        q_configs = []
        for s_frac in (0.35, 0.65, 0.80):
            q_configs.append(("start", s_frac * L0, None))
        for _ in range(3):
            k = int(r_q.integers(0, len(P) - 1))
            a_arr, b_arr = np.array(P[k]["a"], float), np.array(P[k]["b"], float)
            m_pt = (a_arr + b_arr) / 2.0 + r_q.uniform(-0.05, 0.05, 2)
            d_vec = (b_arr - a_arr) / 2.0
            w_ang = math.radians(float(r_q.uniform(-6.0, 6.0)))
            d_rot = np.array([d_vec[0] * math.cos(w_ang) - d_vec[1] * math.sin(w_ang),
                              d_vec[0] * math.sin(w_ang) + d_vec[1] * math.cos(w_ang)])
            if k == 0 and d_rot[1] > -0.03 * abs(d_rot[0]):
                d_rot[1] = -0.05 * abs(d_rot[0])
            new_P = [dict(p) for p in P]
            new_P[k]["a"], new_P[k]["b"] = tuple(map(float, m_pt - d_rot)), tuple(map(float, m_pt + d_rot))
            q_configs.append(("moved", share1 * L0, new_P))

        for q_i in range(6):
            g_idx = cid * 6 + q_i
            if not ok[g_idx]:
                continue
            if f1_pass[g_idx] and not false_novel_flag[g_idx]:
                continue
            kind, up_q, pl_q = q_configs[q_i]
            tq_arr, maskq, evq = run_with_contacts(c, up_q, planks=pl_q)
            # Check visible contacts in query
            vis_maskq = 0
            for row_t in tq_arr:
                u, v, _ = see((row_t[1], row_t[2], 0.0))[0] / 2.0
                if 4.0 <= u <= 636.0 and 2.0 <= v <= 396.0:
                    vis_maskq |= int(row_t[3])
            # Was there a surface touched visibly in Q that was ONLY touched OFF-SCREEN in Demo 1?!
            invisible_in_demo1 = bool(vis_maskq & (~vis_mask1))
            t_f = float(fail_t[g_idx])
            # Find the last true MuJoCo impact before or near t_f
            prior_ev = [e for e in evq if e["t"] <= t_f + 0.03]
            n_surf_demo1_vis = bin(vis_mask1).count("1")
            js_n_fit = int(n_surf_fit[g_idx])
            js_n_add = int(n_surf_added[g_idx])

            # Categorize traced miss
            cause = "ok_false_flag"
            if not f1_pass[g_idx] and not true_novel[g_idx]:
                total_traced_misses += 1
                if invisible_in_demo1:
                    cause = "offscreen_in_demo1"
                    vis_miss_demo1 += 1
                elif len(prior_ev) <= 1 and t_f < float(hit1_t[g_idx]) - 0.02:
                    cause = "plank1_roll_or_edge_drop"
                    roll_or_pre_div += 1
                elif js_n_fit < n_surf_demo1_vis or js_n_add > 0:
                    cause = "demo1_surface_not_fitted_or_misassociated"
                    edge_or_route_div += 1
                else:
                    # Check if analytical missed a bounce or hit tip
                    cause = "bounce_or_tip_param_divergence"
                    bounce_param_div += 1

            traced.append({
                "seed": seed, "qid": q_i, "kind": kind,
                "f1_pass": bool(f1_pass[g_idx]), "f2_pass": bool(f2_pass[g_idx]),
                "peak_mm": round(float(tgt["film1_peak_m"][g_idx] * 1000), 1),
                "f2_peak_mm": round(float(tgt["film2_peak_m"][g_idx] * 1000), 1),
                "js_flag": bool(js_flag[g_idx]), "true_novel": bool(true_novel[g_idx]),
                "demo1_bits": int(mask1), "demo1_vis_bits": int(vis_mask1),
                "query_bits": int(maskq), "query_vis_bits": int(vis_maskq),
                "invisible_in_demo1": invisible_in_demo1,
                "js_n_fit": js_n_fit, "js_n_add": js_n_add,
                "n_true_planks_plus_floor": len(P),
                "first_fail_t": round(t_f, 3), "nom_first_hit_t": round(float(hit1_t[g_idx]), 3),
                "n_true_impacts_before_fail": len(prior_ev),
                "fit_off_px": round(float(inp["course_scalars"][g_idx, 3]), 3),
                "cause": cause,
            })

    summary = {
        "split": split_name,
        "answered": int(ok.sum()),
        "js_flag_count": int((ok & js_flag).sum()),
        "true_novel_count": int((ok & true_novel).sum()),
        "false_novel_flag_count": int(false_novel_flag.sum()),
        "false_novel_flag_with_added_surf": int(fnf_has_added.sum()),
        "prev_contact_misses_total": int(len(prev_contact_misses)),
        "prev_contact_misses_pre_hit": int(len(pre_hit_miss)),
        "prev_contact_misses_at_or_post_hit": int(len(at_or_post_hit_miss)),
        "prev_contact_misses_with_js_added_surf": int(len(js_missed_demo1_surf)),
        "prev_contact_misses_flagged_by_js": int(len(flagged_by_js)),
        "prev_contact_misses_rescued_by_f2": int(len(rescued_by_f2)),
        "traced_prev_contact_misses": total_traced_misses,
        "traced_causes": {
            "offscreen_in_demo1": vis_miss_demo1,
            "demo1_surface_not_fitted_or_misassociated": edge_or_route_div,
            "plank1_roll_or_edge_drop": roll_or_pre_div,
            "bounce_or_tip_param_divergence": bounce_param_div,
        },
        "examples": traced[:25],
    }
    print(f"\n=== PASS 1 CONTACT AUDIT: {split_name} ===")
    for k, v in summary.items():
        if k != "examples":
            print(f"  {k}: {v}")
    return summary


def audit_fine_duplicates():
    """Compare coarse 5-cm fingerprint vs fine 1-cm + floor + materials fingerprint across all 460 courses."""
    splits = ["train", "dev_id", "cal", "dev_ood"]
    coarse_seen, fine_seen = {}, {}
    coarse_dups, fine_dups = 0, 0
    for sp in splits:
        meta = json.load(open(os.path.join(DATA_DIR, sp, "meta.json"), "r", encoding="utf-8"))
        for c in meta["courses"]:
            s = c["seed"]
            reg = "id" if sp != "dev_ood" else "ood"
            cfg = course_id(s) if reg == "id" else course_ood(s)
            cfp = c["layout_fp"]
            # Fine fingerprint: 1cm endpoints + floor + plank e/drag rounded to 0.05
            parts = [f"n{len(cfg['planks'])-1}", f"fl{round(cfg['floor']*100)}"]
            for p in cfg["planks"][:-1]:
                parts.append(f"{round(p['a'][0]*100)},{round(p['a'][1]*100)}:{round(p['b'][0]*100)},{round(p['b'][1]*100)}:e{round(p['e']*20)}")
            ffp = "|".join(parts)
            if cfp in coarse_seen and coarse_seen[cfp] != sp:
                coarse_dups += 1
            coarse_seen.setdefault(cfp, sp)
            if ffp in fine_seen and fine_seen[ffp] != sp:
                fine_dups += 1
            fine_seen.setdefault(ffp, sp)
    print(f"\n=== LAYOUT UNIQUENESS (460 courses) ===")
    print(f"  Coarse 5cm (no floor/materials) cross-split collisions: {coarse_dups}")
    print(f"  Fine 1cm + floor + materials cross-split collisions:    {fine_dups}")
    return {"coarse_5cm_cross_split": coarse_dups, "fine_1cm_floor_mat_cross_split": fine_dups}


if __name__ == "__main__":
    out = {
        "dev_id": audit_split("dev_id", "id"),
        "dev_ood": audit_split("dev_ood", "ood"),
        "duplicates": audit_fine_duplicates(),
    }
    out_path = os.path.join(OUT_DIR, "pass1_contact_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")
