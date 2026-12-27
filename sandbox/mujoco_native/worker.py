"""One local native session. No model training or executable user callbacks."""
import json
import os
import sys
import time
from types import SimpleNamespace

from model import compile_files, describe, motor_joint, require, mj, np
from scenario import Search, Monitor, validate

STATE = mj.mjtState.mjSTATE_INTEGRATION


def state(m, d):
    out = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, d, out, STATE)
    return out


def initial(m, key, noise_seed=None):
    d = mj.MjData(m)
    if key != -1:
        require(type(key) is int and 0 <= key < m.nkey, 'Invalid keyframe.')
        mj.mj_resetDataKeyframe(m, d, key)
    if noise_seed is not None:
        require(type(noise_seed) is int and 0 <= noise_seed <= 999999, 'Invalid paired start seed.')
        rng = np.random.default_rng(noise_seed)
        d.qpos[:] = d.qpos + rng.uniform(-0.1, 0.1, size=m.nq)
        d.qvel[:] = d.qvel + 0.1 * rng.standard_normal(m.nv)
        mj.mj_forward(m, d)
    return d


def frame(m, d, view, tick):
    # mj_step leaves some derived fields at the pre-integration pose. Compute
    # post-step poses and sensors on a separate copy to leave warm starts intact.
    mj.mj_copyData(view, m, d)
    mj.mj_forward(m, view)
    poses = np.column_stack((view.xpos, view.xquat))
    require(np.isfinite(poses).all() and np.isfinite(view.sensordata).all(), 'Nonfinite poses or sensors.')
    return dict(tick=tick, time=d.time, qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), act=d.act.tolist(),
                ctrl=d.ctrl.tolist(), force=view.actuator_force.tolist(), sensors=view.sensordata.tolist(),
                contacts=view.ncon, poses=poses.tolist())


def numbers(values, n):
    require(isinstance(values, list) and len(values) == n and all(type(v) in (int,float) for v in values),
            'Expect one numeric command per actuator.')
    a = np.asarray(values, dtype=float)
    require(np.isfinite(a).all() and (np.abs(a)<=1e8).all(), 'Invalid command magnitude.')
    return a


def controller(m, recipe, steps, *, substeps=1):
    mode = recipe['mode']
    if mode == 'learned':
        from hidden.learned_policy import load_frozen_policy
        pol = load_frozen_policy(recipe, m, substeps=substeps)
        return pol.make_apply_fn(
            m, steps,
            phase_offset=int(recipe.get('phase_offset', 0)),
            held_ctrl=recipe.get('held_ctrl'),
        )
    # All schedule offsets are integer solver ticks relative to the branch.
    schedule = recipe.get('schedule', [])
    require(isinstance(schedule, list) and len(schedule) <= steps, 'Invalid control schedule.')
    commands = {0:numbers(recipe['values'],m.nu)}
    last = -1
    for row in schedule:
        t = row['tick']
        require(type(t) is int and last<t<steps, 'Schedule ticks must increase and lie within the run.')
        commands[t] = numbers(row['values'],m.nu)
        last = t
    require(mode in ('direct','pd'), 'Use direct control, joint PD, or a frozen learned policy.')
    motors = []
    if mode == 'pd':
        kp,kd = numbers([recipe['kp'],recipe['kd']],2)
        require(min(kp,kd)>=0, 'Negative feedback gains.')
        for i in range(m.nu):
            j = motor_joint(m,i)
            if j is not None:
                motors.append((i,m.jnt_qposadr[j],m.jnt_dofadr[j],m.actuator_gear[i,0]*m.actuator_gainprm[i,0]))
        require(motors, 'PD requires a hinge or slide with a direct motor.')
    limited = np.flatnonzero(m.actuator_ctrllimited)
    lo,hi = m.actuator_ctrlrange[limited].T
    target = commands[0]

    def apply(d, tick):
        nonlocal target
        if tick in commands:
            target = commands[tick]
        d.ctrl[:] = target
        for i,q,v,gain in motors:
            d.ctrl[i] = (kp*(target[i]-d.qpos[q])-kd*d.qvel[v])/gain
        d.ctrl[limited] = np.clip(d.ctrl[limited],lo,hi)
    return apply


def verify(m, key, controls, samples, frames, goal=None, noise_seed=None):
    # No browser poses, snapshots or controller code supply the reference state.
    d = initial(m,key,noise_seed=noise_seed)
    scratch = mj.MjData(m)
    peaks = dict(integration=0.,pose=0.,sensor=0.)
    discrepancies = 0
    if goal:
        judge=Monitor(m,goal.rules)
        if not goal.start:
            judge.begin(d)
    def compare(a,b,k):
        peaks[k] = max(peaks[k],float(np.max(np.abs(np.asarray(a)-b),initial=0.)))
    for tick,u in enumerate(controls,1):
        d.ctrl[:] = u
        mj.mj_step(m,d)
        if goal:
            if tick==goal.start:
                judge.begin(d)
            elif tick>goal.start:
                judge.observe(d,tick-goal.start,tick==len(controls))
        if tick not in samples:
            continue
        compare(state(m,d),samples[tick],'integration')
        mj.mj_copyData(scratch,m,d)
        mj.mj_forward(m,scratch)
        f = frames[tick]
        compare(scratch.xpos,np.asarray(f['poses'])[:,:3],'pose')
        compare(scratch.xquat,np.asarray(f['poses'])[:,3:],'pose')
        compare(scratch.sensordata,f['sensors'],'sensor')
        discrepancies += int(scratch.ncon != f['contacts'])
    check=dict(ok=not discrepancies and max(peaks.values())<=1e-9, ticks=len(controls),
               samples=len(samples)-1, maxError=peaks, contactMismatches=discrepancies)
    if goal:
        check['goal']=judge.result()
    return check


def policy_error(exc):
    """Our own refusals name the problem. Anything else would show a raw Python error."""
    from hidden.learned_policy import PolicyAssetError
    if isinstance(exc, PolicyAssetError):
        return str(exc)
    return 'This policy file could not be read. Compare its fields with the cart-pole example.'


class Session:
    def __init__(self, package):
        from copy import copy as _copy
        self.m,self.name,self.used = compile_files(package['root'],package['files'])
        self.m_orig = _copy(self.m)
        self.calibration = None
        cal = package.get('calibration')
        if cal is not None:
            from hidden.cautious_planner import apply_calibration_to_model
            self.m = apply_calibration_to_model(
                self.m_orig, cal['body_ids'], cal['mass_scales_exact'],
                cal['gravity_scale_exact'], cal['friction_scale_exact'],
            )
            self.calibration = cal
        self.view = mj.MjData(self.m)
        self._revision_counter = 1
        self.model_version = 1
        self.branch_id = 'calibrated' if self.calibration is not None else 'original'
        self.branch_label = 'Calibrated (saved)' if self.calibration is not None else 'Original model'
        self.branches = {}
        self._fit_previews = {}
        self._active_recording_digest = None
        self._hidden = None
        self._sbi = None
        self.last_recipe = None
        self.policy_provenance = None
        self.last_audit = None
        self.noise_seed = None
        self.external_policies = {}
        self.external_policy_error = None
        ext_pol = package.get('external_policy')
        if ext_pol is not None:
            try:
                from hidden.learned_policy import validate_and_load_external_policy
                pol, asset = validate_and_load_external_policy(ext_pol, self.m, register=True)
                self.external_policies[pol.policy_id] = asset
            except Exception as exc:
                self.external_policy_error = policy_error(exc)
        self.reset(-1)
        self._save_branch_state()

    def _save_branch_state(self):
        from copy import copy as _copy
        self.branches[self.branch_id] = dict(
            id=self.branch_id,
            label=self.branch_label,
            m=_copy(self.m),
            calibration=self.calibration,
            key=self.key,
            noise_seed=self.noise_seed,
            samples=dict(self.samples),
            frames=dict(self.frames),
            controls=list(self.controls),
            last_recipe=self.last_recipe,
            policy_provenance=dict(self.policy_provenance) if self.policy_provenance is not None else None,
            active_recording_digest=self._active_recording_digest,
            model_version=self.model_version,
        )

    def _branch_list(self):
        return [
            dict(id=b['id'], label=b['label'], active=(b['id'] == self.branch_id),
                 calibrated=(b['calibration'] is not None), frames=len(b['frames']), controls=len(b['controls']))
            for b in self.branches.values()
        ]

    def reset(self, key, noise_seed=None):
        self.search=None
        d = initial(self.m,key,noise_seed=noise_seed)
        f = frame(self.m,d,self.view,0)
        self.key,self.noise_seed = key,noise_seed
        self.samples,self.frames,self.controls = {0:state(self.m,d)},{0:f},[]
        self.last_recipe = None
        self.policy_provenance = None
        self.last_audit = None
        # Invalidate hidden-mechanism evidence bound to a different keyframe or reset state
        self._hidden = None
        self._save_branch_state()
        return dict(frames=[f],key=key,noise_seed=noise_seed,branch=self.branch_id,branches=self._branch_list(),model_version=self.model_version)

    def run(self, start, steps, recipe, stride, goal=None):
        self.search=None
        m = self.m
        require(type(start) is int and start in self.samples,'Choose a recorded frame.')
        require(type(steps) is int and steps>0 and start+steps<=30000,'Keep each timeline within 30,000 solver steps.')
        require(type(stride) is int and stride>0,'Invalid sample interval.')
        eff_recipe = dict(recipe)
        if eff_recipe.get('mode') == 'learned':
            from hidden.learned_policy import canonicalize_learned_recipe, load_frozen_policy
            pol_pre = load_frozen_policy(eff_recipe, m, external_policies=self.external_policies)
            if eff_recipe.get('reset_phase') is True:
                eff_recipe['phase_offset'] = 0
                eff_recipe['held_ctrl'] = None
                eff_recipe.pop('reset_phase', None)
            elif start > 0 and eff_recipe.get('phase_offset') is None:
                prev = self.policy_provenance
                if (
                    prev is not None
                    and prev.get('verified')
                    and isinstance(prev.get('recipe'), dict)
                    and prev['recipe'].get('mode') == 'learned'
                    and prev['recipe'].get('policy_id') == pol_pre.policy_id
                    and prev['recipe'].get('weights_sha256') == pol_pre.weights_sha256
                    and prev['recipe'].get('channel_digest') == pol_pre.channel_digest
                    and int(prev.get('start_tick', 0)) <= start <= len(self.controls)
                ):
                    prev_phase = int(prev['recipe'].get('phase_offset', 0))
                    prev_start = int(prev.get('start_tick', 0))
                    new_phase = (prev_phase + (start - prev_start)) % pol_pre.frame_skip
                    eff_recipe['phase_offset'] = new_phase
                    eff_recipe['held_ctrl'] = self.controls[start - 1].tolist() if new_phase != 0 else None
            eff_recipe, _ = canonicalize_learned_recipe(eff_recipe, m, external_policies=self.external_policies)
        apply = controller(m,eff_recipe,steps)
        samples = {k:v for k,v in self.samples.items() if k<=start}
        frames = {k:v for k,v in self.frames.items() if k<=start}
        controls = self.controls[:start]
        count = len(samples)+(steps+stride-1)//stride
        width = m.nbody*7+m.nq+m.nv+m.na+m.nsensordata+2*m.nu+8
        require(count<=2401 and width*count<=1200000 and (start+steps)*m.nu<=2000000,
                'Timeline too large. Reset or reduce the duration or sample rate.')
        d = mj.MjData(m)
        mj.mj_setState(m,d,samples[start],STATE)
        begin = time.perf_counter()
        for k in range(steps):
            apply(d,k)
            controls.append(d.ctrl.copy())
            mj.mj_step(m,d)
            if np.any(d.warning.number):
                raise ValueError('MuJoCo reported a numerical or capacity warning. Reduce the command or check the model.')
            if (k+1)%stride==0 or k+1==steps:
                t = start+k+1
                samples[t] = state(m,d)
                require(np.isfinite(samples[t]).all(),'Unstable native state.')
                frames[t] = frame(m,d,self.view,t)
        ms = (time.perf_counter()-begin)*1000
        check = verify(m,self.key,controls,samples,frames,goal,noise_seed=self.noise_seed)
        if goal:
            require(check['ok'] and check['goal']['ok'],'Candidate failed native replay. Original timeline preserved.')
        self.samples,self.frames,self.controls = samples,frames,controls
        self.last_recipe = dict(eff_recipe) if start == 0 else None
        from hidden.controller_audit import describe_controller_spec, policy_fingerprint as _pfp
        spec_meta = describe_controller_spec(m, eff_recipe)
        src_id = dict(
            mode=eff_recipe['mode'],
            policy_fingerprint=_pfp(eff_recipe),
            **({
                'policy_id': spec_meta.get('policy_id'),
                'policy_name': spec_meta.get('policy_name'),
                'algorithm': spec_meta.get('algorithm'),
                'architecture': spec_meta.get('architecture'),
                'weights_sha256': spec_meta.get('weights_sha256'),
                'channel_digest': spec_meta.get('channel_digest'),
                'source': spec_meta.get('source'),
                'frame_skip': spec_meta.get('frame_skip'),
                'phase_offset': spec_meta.get('phase_offset'),
                'control_hz': spec_meta.get('control_hz'),
                'runtime': spec_meta.get('runtime'),
            } if eff_recipe['mode'] == 'learned' else {}),
        )
        self.policy_provenance = dict(
            available=True,
            verified=True,
            reason=None,
            recipe=eff_recipe,
            policy_fingerprint=_pfp(eff_recipe),
            source_identity=src_id,
            recording_consistency='live_captured',
            verification_scope='live_captured',
            start_tick=int(start),
            steps=int(steps),
            key=int(self.key),
            source='live_run',
        )
        self.last_audit = None
        self._save_branch_state()
        return dict(frames=list(frames.values()),verification=check,ms=ms,key=self.key,
                    branch=self.branch_id,model_version=self.model_version,
                    policy_provenance=self.policy_provenance)

    def _load_sbi(self):
        if self._sbi is None:
            try:
                from pathlib import Path
                from hidden.eval_gate_b import CKPT_PATH, load_sbi_checkpoint
                if Path(CKPT_PATH).exists():
                    self._sbi, _ = load_sbi_checkpoint(CKPT_PATH, device='cpu')
                    self._sbi.eval()
            except Exception:
                self._sbi = False
        return None if self._sbi is False else self._sbi

    def _current_initial_state(self):
        from hidden.recording import get_initial_state_dict
        return get_initial_state_dict(self.m, key=self.key)

    def export_recording(self, q):
        """Export the user's current native simulated timeline as a lossless v2 recording JSON."""
        from hidden.recording import MAX_RECORDING_STEPS, build_recording
        from hidden.sbi_features import N_TICKS, get_machine_parts
        n_steps = len(self.controls)
        require(n_steps >= 3, 'Simulate at least 3 solver steps before exporting a recording.')
        require(n_steps <= MAX_RECORDING_STEPS,
                f'Timeline duration ({n_steps} steps) exceeds the {MAX_RECORDING_STEPS}-step recording export limit.')
        _, bodies = get_machine_parts(self.m)
        require(len(bodies) > 0, 'This model has no dynamic bodies to record.')
        n_samples = int(q.get('samples', N_TICKS))
        require(3 <= n_samples <= min(200, n_steps), f'Cannot sample {n_samples} points from a {n_steps}-step timeline.')
        ticks = np.rint(np.linspace(max(1, n_steps // n_samples), n_steps, n_samples)).astype(np.int64)
        ticks = np.maximum.accumulate(np.maximum(ticks, 1))
        for k in range(1, len(ticks)):
            if ticks[k] <= ticks[k - 1]:
                ticks[k] = ticks[k - 1] + 1
        require(int(ticks[-1]) <= n_steps, 'Timeline too short for distinct sample ticks; simulate longer.')
        d = initial(self.m, self.key, noise_seed=self.noise_seed)
        b_arr = np.asarray(bodies, dtype=np.int32)
        n_used = int(ticks[-1])
        ctrl_out = np.asarray(self.controls[:n_used], dtype=np.float64).reshape(n_used, self.m.nu)
        x_out = np.zeros((len(ticks), len(bodies), 3), dtype=np.float64)
        tick_map = {int(tk): idx for idx, tk in enumerate(ticks)}
        for s in range(1, n_used + 1):
            d.ctrl[:] = ctrl_out[s - 1]
            mj.mj_step(self.m, d)
            if s in tick_map:
                mj.mj_kinematics(self.m, d)
                x_out[tick_map[s]] = d.xipos[b_arr]
        exp_recipe = None
        if (
            self.policy_provenance is not None
            and self.policy_provenance.get('verified')
            and int(self.policy_provenance.get('start_tick', -1)) == 0
            and int(self.policy_provenance.get('steps', -1)) >= n_used
        ):
            exp_recipe = self.policy_provenance.get('recipe')
        elif self.last_recipe is not None:
            exp_recipe = self.last_recipe
        rec = build_recording(
            self.m, ticks, None, x_out,
            source='native_export', model_name=self.name, key=self.key,
            initial_state=self._current_initial_state(),
            ctrl=ctrl_out,
            controller_recipe=exp_recipe,
        )
        return dict(recording=rec)

    def export_demo_fixture(self, q):
        """Explicitly isolated synthetic fixture generator. NEVER mutates `self.m` or the timeline."""
        from copy import copy as _copy
        from hidden.cautious_planner import simulate_fx_track
        from hidden.effects import EffectSet, EffectTerm
        from hidden.recording import build_recording
        from hidden.sbi_features import N_TICKS, get_machine_parts, sample_clip_commands
        kind = str(q.get('kind', 'shift'))
        require(kind in ('shift', 'tether', 'clean'), 'Demo fixture kind must be shift, tether, or clean.')
        joints, bodies = get_machine_parts(self.m)
        require(len(bodies) > 0, 'This model has no dynamic bodies.')
        rng = np.random.default_rng(int(q.get('seed', 20261222)))
        dur = float(q.get('duration_s', min(0.8, max(0.35, 60.0 * float(self.m.opt.timestep)))))
        init_st = self._current_initial_state()
        ticks1, u1 = sample_clip_commands(self.m, rng, amp=0.25, duration_s=dur, n_ticks=N_TICKS)
        ticks2, u2 = sample_clip_commands(self.m, rng, amp=0.75, duration_s=dur, n_ticks=N_TICKS)

        m_truth = _copy(self.m)
        fx_truth = EffectSet()
        truth_meta: dict = dict(kind=kind)
        if kind == 'shift':
            b_arr = np.asarray(bodies, dtype=np.int32)
            m_scales = np.exp(rng.uniform(-0.30, 0.30, size=len(bodies)))
            g_scale = float(np.exp(rng.uniform(-0.15, 0.15)))
            f_scale = float(np.exp(rng.uniform(-0.30, 0.30)))
            m_truth.body_mass[b_arr] *= m_scales
            m_truth.body_inertia[b_arr] *= m_scales[:, None]
            m_truth.opt.gravity[2] *= g_scale
            m_truth.geom_friction[:, 0] *= f_scale
            mj.mj_setConst(m_truth, mj.MjData(m_truth))
            truth_meta.update(mass_scales=[round(float(v), 3) for v in m_scales],
                              gravity_scale=round(g_scale, 3), friction_scale=round(f_scale, 3))
        elif kind == 'tether':
            require(len(joints) > 0, 'Tether demo requires at least one hinge or slide joint.')
            j0 = int(joints[0])
            qa0 = int(m_truth.jnt_qposadr[j0])
            d_tmp = initial(m_truth, self.key)
            from hidden.fast_sim import build_control_array
            c1 = build_control_array(ticks1, u1)
            qs = []
            for s in range(len(c1)):
                d_tmp.ctrl[:] = c1[s]; mj.mj_step(m_truth, d_tmp)
                qs.append(float(d_tmp.qpos[qa0]))
            q_lo, q_hi = float(min(qs)), float(max(qs))
            q_span = max(0.08, q_hi - q_lo)
            jb = int(m_truth.jnt_bodyid[j0])
            eff_m = float(m_truth.body_mass[jb]) if int(m_truth.jnt_type[j0]) == int(mj.mjtJoint.mjJNT_SLIDE) else max(float(np.mean(m_truth.body_inertia[jb])), 0.08)
            th = q_hi + 0.15 * q_span
            fx_truth = EffectSet(terms=(
                EffectTerm('joint', 'pos', 'pull', idx=j0, side=1.0, threshold=th,
                           strength=min(40.0, max(4.0, 24.0 * eff_m)), width=max(0.05, 0.25 * q_span)).resolved(m_truth),
            ))
            jname = mj.mj_id2name(m_truth, mj.mjtObj.mjOBJ_JOINT, j0) or f'joint_{j0}'
            truth_meta.update(joint=jname, threshold=round(th, 4))

        sigma = float(q.get('sigma_obs', 0.002))
        y1, ok1 = simulate_fx_track(m_truth, fx_truth, ticks1, u1, bodies, initial_state=init_st)
        y2, ok2 = simulate_fx_track(m_truth, fx_truth, ticks2, u2, bodies, initial_state=init_st)
        require(ok1 and ok2, 'Could not simulate a stable synthetic demo fixture on this model.')
        obs1 = y1 + rng.normal(0.0, sigma, size=y1.shape)
        obs2 = y2 + rng.normal(0.0, sigma, size=y2.shape)
        rec1 = build_recording(self.m, ticks1, u1, obs1, source=f'synthetic_demo_{kind}',
                               model_name=self.name, key=self.key, initial_state=init_st, metadata=truth_meta)
        rec2 = build_recording(self.m, ticks2, u2, obs2, source=f'synthetic_demo_{kind}_heldout',
                               model_name=self.name, key=self.key, initial_state=init_st, metadata=truth_meta)
        return dict(recording=rec1, heldout_recording=rec2, synthetic_truth=truth_meta)

    def fit_recording(self, q):
        """Fit mass/gravity/friction on a COPY from a validated recording. NEVER mutates `self.m` or timeline!"""
        import uuid
        from hidden.cautious_planner import apply_calibration_to_model, fit_model_to_clips
        from hidden.recording import validate_recording
        from hidden.sbi_features import get_machine_parts
        require('recording' in q and q['recording'] is not None,
                'Load a recording JSON before fitting. Synthetic demo data is never generated automatically.')
        _, bodies = get_machine_parts(self.m)
        init_st = self._current_initial_state()
        clip1, meta1 = validate_recording(q['recording'], self.m, expected_key=self.key, expected_initial_state=init_st)

        heldout_clip = None
        heldout_meta = None
        if q.get('heldout_recording') is not None:
            heldout_clip, heldout_meta = validate_recording(
                q['heldout_recording'], self.m, expected_key=self.key, expected_initial_state=init_st
            )

        sigma = float(q.get('sigma_obs', 0.002))
        _, fit_info = fit_model_to_clips(
            self.m, [clip1], np.asarray(bodies, dtype=np.int32),
            sigma=sigma, nthread=8, initial_state=init_st, heldout_clip=heldout_clip,
        )
        fit_id = uuid.uuid4().hex[:10]
        step_mass = [float(v) for v in fit_info['mass_scales_exact']]
        step_grav = float(fit_info['gravity_scale_exact'])
        step_fric = float(fit_info['friction_scale_exact'])
        body_ids = list(fit_info['body_ids'])

        # Accumulate exact cumulative scales relative to `self.m_orig` + ordered provenance chain
        if self.calibration is not None:
            require(list(self.calibration['body_ids']) == body_ids,
                    'Chained calibration body list does not match prior calibration.')
            prior_chain = list(self.calibration.get('chain') or [dict(
                step=1,
                source=self.calibration.get('source', 'saved'),
                recording_digest=self.calibration.get('recording_digest'),
                mass_scales_exact=[float(v) for v in self.calibration['mass_scales_exact']],
                gravity_scale_exact=float(self.calibration['gravity_scale_exact']),
                friction_scale_exact=float(self.calibration['friction_scale_exact']),
                cumulative_mass_scales_exact=[float(v) for v in self.calibration['mass_scales_exact']],
                cumulative_gravity_scale_exact=float(self.calibration['gravity_scale_exact']),
                cumulative_friction_scale_exact=float(self.calibration['friction_scale_exact']),
            )])
            cum_mass = [float(a) * float(b) for a, b in zip(self.calibration['mass_scales_exact'], step_mass)]
            cum_grav = float(self.calibration['gravity_scale_exact']) * step_grav
            cum_fric = float(self.calibration['friction_scale_exact']) * step_fric
        else:
            prior_chain = []
            cum_mass = list(step_mass)
            cum_grav = step_grav
            cum_fric = step_fric

        chain = prior_chain + [dict(
            step=len(prior_chain) + 1,
            source=meta1['source'],
            recording_digest=meta1['digest'],
            mass_scales_exact=step_mass,
            gravity_scale_exact=step_grav,
            friction_scale_exact=step_fric,
            cumulative_mass_scales_exact=cum_mass,
            cumulative_gravity_scale_exact=cum_grav,
            cumulative_friction_scale_exact=cum_fric,
        )]
        # Build `m_fit` directly from `self.m_orig` using the exact cumulative scales so save/reopen is bit-identical!
        m_fit = apply_calibration_to_model(self.m_orig, body_ids, cum_mass, cum_grav, cum_fric)
        cal_payload = dict(
            version=2,
            body_ids=body_ids,
            mass_scales_exact=cum_mass,
            gravity_scale_exact=cum_grav,
            friction_scale_exact=cum_fric,
            source=meta1['source'],
            recording_digest=meta1['digest'],
            chain=chain,
        )
        # Track the active recording on this branch and invalidate previews bound to replaced recordings
        self._active_recording_digest = meta1['digest']
        for old_id in [
            fid for fid, pv in self._fit_previews.items()
            if pv['base_branch_id'] == self.branch_id and pv['recording_digest'] != meta1['digest']
        ]:
            del self._fit_previews[old_id]
        self._fit_previews[fit_id] = dict(
            fit_id=fit_id,
            m_fit=m_fit,
            calibration=cal_payload,
            fit_info=fit_info,
            source_meta=meta1,
            heldout_meta=heldout_meta,
            base_model_version=self.model_version,
            base_branch_id=self.branch_id,
            base_key=self.key,
            recording_digest=meta1['digest'],
        )
        if len(self._fit_previews) > 12:
            del self._fit_previews[next(iter(self._fit_previews))]
        return dict(
            fit_id=fit_id,
            applied=False,
            fit=fit_info,
            source=meta1,
            heldout_source=heldout_meta,
            calibration_depth=len(chain),
            model_version=self.model_version,
            branch=self.branch_id,
            branches=self._branch_list(),
        )

    def apply_fit(self, q):
        """Explicitly apply a previewed fit into a NEW branch, preserving the original branch and its controls."""
        from copy import copy as _copy
        fit_id = str(q.get('fit_id', ''))
        require(fit_id in self._fit_previews, 'Fit preview not found, expired, or invalidated by a newer recording. Run Fit recording first.')
        prev = self._fit_previews[fit_id]
        require(
            prev['base_branch_id'] == self.branch_id
            and prev['base_model_version'] == self.model_version
            and prev['base_key'] == self.key,
            'Branch, model revision, or start state changed since this fit preview was computed. Re-run Fit recording on the current branch.',
        )
        if q.get('recording_digest') is not None:
            require(
                str(q['recording_digest']) == prev['recording_digest'],
                'Fit preview recording_digest does not match the active recording. Re-run Fit recording.',
            )
        if self._active_recording_digest is not None:
            require(
                prev['recording_digest'] == self._active_recording_digest,
                'Fit preview belongs to a replaced recording. Re-run Fit recording on the active recording.',
            )
        # Consume preview so it cannot be applied twice
        self._fit_previews.pop(fit_id)
        # Preserve current branch snapshot before switching to the new calibrated branch!
        self._save_branch_state()
        new_id = f'cal_{fit_id[:6]}'
        self._revision_counter += 1
        self.model_version = self._revision_counter
        self.branch_id = new_id
        self.branch_label = f"Calibrated ({prev['source_meta']['source']})"
        self.m = _copy(prev['m_fit'])
        self.calibration = prev['calibration']
        self.view = mj.MjData(self.m)
        self._hidden = None
        self._active_recording_digest = None
        self.search = None
        self.last_recipe = None
        self.policy_provenance = None
        self.last_audit = None
        d = initial(self.m, self.key, noise_seed=self.noise_seed)
        f = frame(self.m, d, self.view, 0)
        self.samples, self.frames, self.controls = {0: state(self.m, d)}, {0: f}, []
        self._save_branch_state()
        return dict(
            applied=True,
            branch=self.branch_id,
            branch_label=self.branch_label,
            branches=self._branch_list(),
            model_version=self.model_version,
            calibration=self.calibration,
            model=describe(self.m),
            frames=list(self.frames.values()),
            key=self.key,
        )

    def switch_branch(self, q):
        """Switch between preserved branches (e.g., 'original' vs calibrated branch) without losing controls/frames."""
        from copy import copy as _copy
        target = str(q.get('branch', ''))
        require(target in self.branches, f'Unknown branch: {target}')
        self._save_branch_state()
        b = self.branches[target]
        self.branch_id = b['id']
        self.branch_label = b['label']
        self.m = _copy(b['m'])
        self.calibration = b['calibration']
        self.view = mj.MjData(self.m)
        self.key = b['key']
        self.noise_seed = b.get('noise_seed')
        self.samples = dict(b['samples'])
        self.frames = dict(b['frames'])
        self.controls = list(b['controls'])
        self.last_recipe = b.get('last_recipe')
        self.policy_provenance = dict(b['policy_provenance']) if b.get('policy_provenance') is not None else None
        self._active_recording_digest = b.get('active_recording_digest')
        self.model_version = b['model_version']
        self.search = None
        self._hidden = None
        self.last_audit = None
        return dict(
            branch=self.branch_id,
            branch_label=self.branch_label,
            branches=self._branch_list(),
            model_version=self.model_version,
            calibration=self.calibration,
            policy_provenance=self.policy_provenance,
            model=describe(self.m),
            frames=list(self.frames.values()),
            key=self.key,
            controls_count=len(self.controls),
        )

    def _native_assess_branch(self, start, steps, rules, recipe):
        require(type(start) is int and start in self.samples, f'Choose a recorded branch tick (got {start}).')
        validate(self.m, rules, int(steps))
        r_mode = recipe.get('mode', 'direct')
        r_kp = float(recipe.get('kp', 42.0))
        r_kd = float(recipe.get('kd', 9.0))
        q = dict(start=start, steps=int(steps), mode=r_mode, kp=r_kp, kd=r_kd, budget=1, stages=1, rules=rules)
        return Search(self, q, controller).assess(recipe)

    def check_hidden(self, q):
        """Inspect surviving hidden explanations from a REAL validated recording (Clip 1)."""
        import uuid
        from hidden.cautious_planner import analyze_model_recording
        from hidden.recording import validate_recording
        from hidden.sbi_features import N_TICKS
        require('recording' in q and q['recording'] is not None,
                'Load a recording JSON before checking hidden mechanisms. Synthetic inputs are never manufactured silently.')
        init_st = self._current_initial_state()
        clip1, meta1 = validate_recording(
            q['recording'], self.m, expected_key=self.key, expected_initial_state=init_st, require_samples=N_TICKS
        )
        sigma = float(q.get('sigma_obs', 0.002))
        selector = str(q.get('selector', 'new_ground'))
        task = None
        recipe = q.get('recipe')
        start_tick = int(q.get('start', 0))
        snapshot = self.samples.get(start_tick)
        native_verdict = None
        if q.get('rules') and q.get('steps'):
            validate(self.m, q['rules'], int(q['steps']))
            task = dict(steps=int(q['steps']), rules=q['rules'])
            if recipe is not None:
                native_verdict = self._native_assess_branch(start_tick, int(q['steps']), q['rules'], recipe)

        res = analyze_model_recording(
            self.m, [clip1], sbi_model=self._load_sbi(), task=task, recipe=recipe,
            snapshot=snapshot, start_tick=start_tick, native_verdict=native_verdict,
            sigma_obs=sigma, selector=selector, fit_physics=False,
            track_body=q.get('track_body'), initial_state=init_st, device='cpu', nthread=8,
        )
        evidence_id = f'ev_{uuid.uuid4().hex[:10]}'
        out = {
            k: v for k, v in res.items()
            if k not in ('m_fit', 'surviving_raw', 'tracks_proposed', 'valid_proposed', 'tracks_current', 'valid_current', 'observed_current')
        }
        out['evidence_id'] = evidence_id
        out['source'] = meta1
        out['clip_digests'] = [meta1['digest']]
        out['model_version'] = self.model_version
        out['branch'] = self.branch_id
        out['n_clips'] = 1
        out['max_clips'] = 2
        out['max_clips_reached'] = False
        self._hidden = dict(
            evidence_id=evidence_id,
            clips=[clip1],
            clip_metas=[meta1],
            initial_state=init_st,
            key=self.key,
            model_version=self.model_version,
            branch_id=self.branch_id,
            sigma=sigma,
            selector=selector,
            test_action=res['test_action'],
            m_fit=res['m_fit'],
            surviving_raw=res['surviving_raw'],
            tracks_current=res['tracks_current'],
            valid_current=res['valid_current'],
            observed_current=None,
            rung=res['rung'],
            surprise_triggered=res['surprise']['triggered'],
            evidence_quality=res['evidence_quality'],
            track_body=res['tracked_body']['id'],
            last_response=dict(out),
        )
        return out

    def run_hidden_test(self, q):
        """Compare a REAL validated second recording (Clip 2) against the Clip 1 hypotheses on the EXACT executed action."""
        import uuid
        require(self._hidden is not None, 'Run "Check hidden" on Clip 1 first.')
        st = self._hidden
        require(st['model_version'] == self.model_version and st['branch_id'] == self.branch_id and st['key'] == self.key,
                'Model or start state changed since Clip 1 was analyzed. Re-run Check hidden.')
        if q.get('evidence_id') is not None:
            require(str(q['evidence_id']) == st['evidence_id'],
                    'Stale hidden-mechanism evidence_id. Re-run Check hidden on Clip 1.')
        require(len(st['clips']) < 2, 'Two recordings already analyzed (encoder supports 1 or 2 clips). Start a new Check hidden to test another pair.')
        require('recording' in q and q['recording'] is not None,
                'Load a second recording JSON (Clip 2) executed under the test controls. External uncertainty cannot be resolved by a simulated preview.')

        from hidden.cautious_planner import evaluate_test_clip_against_hypotheses
        from hidden.fast_sim import build_control_array
        from hidden.recording import validate_recording
        from hidden.sbi_features import N_TICKS
        clip2, meta2 = validate_recording(
            q['recording'], self.m, expected_key=st['key'], expected_initial_state=st['initial_state'], require_samples=N_TICKS
        )

        # Compare Clip 2's exact dense controls against the suggested test controls
        ta = st['test_action']
        same_ticks = (clip2[0].tolist() == ta['ticks'])
        same_u = False
        if same_ticks:
            c2 = build_control_array(clip2[0], clip2[1])
            c_sug = build_control_array(np.asarray(ta['ticks'], dtype=np.int64), np.asarray(ta['u'], dtype=np.float64))
            same_u = bool(c2.shape == c_sug.shape and np.allclose(c2, c_sug, atol=1e-6))

        task = None
        recipe = q.get('recipe')
        start_tick = int(q.get('start', 0))
        snapshot = self.samples.get(start_tick)
        native_verdict = None
        if q.get('rules') and q.get('steps'):
            validate(self.m, q['rules'], int(q['steps']))
            task = dict(steps=int(q['steps']), rules=q['rules'])
            if recipe is not None:
                native_verdict = self._native_assess_branch(start_tick, int(q['steps']), q['rules'], recipe)

        res = evaluate_test_clip_against_hypotheses(
            st['m_fit'], st['surviving_raw'], st['clips'][0], clip2,
            sigma_obs=st['sigma'], track_body=q.get('track_body', st['track_body']),
            initial_state=st['initial_state'], sbi_model=self._load_sbi(),
            task=task, recipe=recipe, snapshot=snapshot, start_tick=start_tick,
            native_verdict=native_verdict, device='cpu', nthread=8,
        )
        evidence_id = f'ev_{uuid.uuid4().hex[:10]}'
        out = {
            k: v for k, v in res.items()
            if k not in ('surviving_raw', 'tracks_current', 'valid_current', 'observed_current')
        }
        out['evidence_id'] = evidence_id
        out['source'] = meta2
        out['clip_digests'] = [st['clip_metas'][0]['digest'], meta2['digest']]
        out['matched_suggested_test'] = same_u
        out['model_version'] = self.model_version
        out['branch'] = self.branch_id
        out['max_clips'] = 2

        st['evidence_id'] = evidence_id
        st['clips'] = [st['clips'][0], clip2]
        st['clip_metas'] = [st['clip_metas'][0], meta2]
        st['surviving_raw'] = res['surviving_raw']
        st['tracks_current'] = res['tracks_current']
        st['valid_current'] = res['valid_current']
        st['observed_current'] = res['observed_current']
        st['rung'] = res['rung']
        st['surprise_triggered'] = res['surprise']['triggered']
        st['evidence_quality'] = res['evidence_quality']
        st['track_body'] = res['tracked_body']['id']
        st['last_response'] = dict(out)
        return out

    def retrack_hidden(self, q):
        """Re-render the CURRENT 1- or 2-clip hidden analysis for a newly selected tracked body without losing Clip 2."""
        require(self._hidden is not None, 'No active hidden-mechanism analysis to re-track.')
        st = self._hidden
        require(st['model_version'] == self.model_version and st['branch_id'] == self.branch_id and st['key'] == self.key,
                'Model or start state changed since hidden analysis was run. Re-run Check hidden.')
        if q.get('evidence_id') is not None:
            require(str(q['evidence_id']) == st['evidence_id'],
                    'Stale hidden-mechanism evidence_id. Re-run Check hidden.')
        from hidden.cautious_planner import project_hidden_for_body
        out = project_hidden_for_body(st['m_fit'], st, track_body=q.get('track_body'))
        st['track_body'] = out['tracked_body']['id']
        st['last_response'] = dict(out)
        return out

    def clear_hidden(self, q=None):
        """Explicitly clear active hidden-mechanism evidence and stale fit previews on the current branch."""
        self._hidden = None
        self._active_recording_digest = None
        for old_id in [fid for fid, pv in self._fit_previews.items() if pv['base_branch_id'] == self.branch_id]:
            del self._fit_previews[old_id]
        return dict(cleared=True, branch=self.branch_id, model_version=self.model_version)

    def _reconstruct_prefix_snapshots(self, required_ticks):
        """Deterministically reconstruct missing boundary snapshots from `self.controls` independent of render stride.

        Verifies parity against all existing sampled states/frames and inserts missing boundary ticks in sorted order.
        """
        missing = sorted({int(t) for t in required_ticks if 0 <= int(t) <= len(self.controls) and int(t) not in self.samples})
        if not missing:
            return True, None
        max_need = max(missing)
        d = initial(self.m, self.key, noise_seed=self.noise_seed)
        scratch = mj.MjData(self.m)
        if 0 in self.samples and float(np.max(np.abs(state(self.m, d) - self.samples[0]))) > 1e-9:
            return False, 'Initial state mismatch when reconstructing policy boundary snapshot.'
        for tick in range(1, max_need + 1):
            d.ctrl[:] = self.controls[tick - 1]
            mj.mj_step(self.m, d)
            if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
                return False, f'Numerical warning at tick {tick} while reconstructing policy boundary.'
            st_t = state(self.m, d)
            if tick in self.samples:
                if float(np.max(np.abs(st_t - self.samples[tick]))) > 1e-9:
                    return False, f'Replay state mismatch at tick {tick} while reconstructing policy boundary.'
            elif tick in missing:
                self.samples[tick] = st_t
                self.frames[tick] = frame(self.m, d, scratch, tick)
        # Keep samples and frames sorted by tick key for deterministic timeline playback
        self.samples = {k: self.samples[k] for k in sorted(self.samples)}
        self.frames = {k: self.frames[k] for k in sorted(self.frames)}
        return True, None

    def load_policy(self, q):
        """Load and strictly verify an independently supplied external feedforward policy without repo edits."""
        from hidden.learned_policy import (
            list_available_policies,
            validate_and_load_external_policy,
            _policy_summary_entry,
        )
        payload = q.get('policy') if isinstance(q.get('policy'), dict) else q
        try:
            pol, asset = validate_and_load_external_policy(payload, self.m, register=True)
        except Exception as exc:
            spec_hint = payload.get('spec') or payload.get('policy_spec') or payload
            return dict(
                ok=False,
                compatible=False,
                error=policy_error(exc),
                policy_id=spec_hint.get('policy_id') if isinstance(spec_hint, dict) else None,
                name=spec_hint.get('name') if isinstance(spec_hint, dict) else None,
                available_policies=list_available_policies(self.m, external_policies=self.external_policies),
            )
        self.external_policies[pol.policy_id] = asset
        self.external_policy_error = None
        summary = _policy_summary_entry(self.m, pol.policy_id, asset['spec'], source_kind='external')
        return dict(
            ok=True,
            compatible=True,
            error=None,
            policy=summary,
            available_policies=list_available_policies(self.m, external_policies=self.external_policies),
        )

    def restore_policy(self, q):
        """Validate and restore a preserved controller recipe after reopening a saved .aiworld replay.

        Reconstructs exact boundary snapshots (`start_tick`, `start_tick + steps`) independent of render
        stride and requires native replay parity before marking provenance verified.
        """
        from hidden.controller_audit import validate_policy_provenance
        prov = q.get('policy_provenance')
        recipe = q.get('controller_recipe')
        ext_pol = q.get('external_policy')
        ext_err = self.external_policy_error
        if ext_pol is not None:
            try:
                from hidden.learned_policy import validate_and_load_external_policy
                pol_ext, asset_ext = validate_and_load_external_policy(ext_pol, self.m, register=True)
                self.external_policies[pol_ext.policy_id] = asset_ext
                ext_err = None
            except Exception as exc:
                ext_err = policy_error(exc)
        if prov is None and recipe is None:
            self.policy_provenance = dict(
                available=False, verified=False,
                reason='Saved world contains an open-loop control log only (no original controller recipe stored). Replay works, but reactive counterfactual auditing requires the original controller.',
                recipe=None, start_tick=0, steps=len(self.controls), key=int(self.key), source='replay_only',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

        rec_use = recipe if recipe is not None else (prov.get('recipe') if isinstance(prov, dict) else None)
        start_tick = int(prov.get('start_tick', 0)) if isinstance(prov, dict) else 0
        steps = int(prov.get('steps', len(self.controls) - start_tick)) if isinstance(prov, dict) else len(self.controls)
        if rec_use is None:
            self.policy_provenance = dict(
                available=False, verified=False,
                reason='No controller recipe was included in the saved provenance.',
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key), source='missing_recipe',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

        end_tick = start_tick + steps
        if start_tick < 0 or steps <= 0 or end_tick > len(self.controls):
            self.policy_provenance = dict(
                available=False, verified=False,
                reason=f'Saved controller span [{start_tick}, {end_tick}] does not fit inside the {len(self.controls)}-step control log.',
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key), source='invalid_span',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

        # Reconstruct exact start & end boundary snapshots even if render stride skipped them!
        ok_rec, rec_err = self._reconstruct_prefix_snapshots([start_tick, end_tick])
        if not ok_rec:
            self.policy_provenance = dict(
                available=False, verified=False,
                reason=rec_err or f'Could not reconstruct exact snapshot at tick {start_tick}.',
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key), source='missing_snapshot',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

        # Require full native replay verification before claiming verified status!
        nat_check = verify(self.m, self.key, self.controls, self.samples, self.frames, noise_seed=self.noise_seed)
        if not nat_check['ok']:
            self.policy_provenance = dict(
                available=False, verified=False,
                reason='Native replay verification failed on the reopened control log.',
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key), source='replay_failed',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

        expected_qpos = self.frames[end_tick]['qpos'] if end_tick in self.frames else None
        if rec_use.get('mode') == 'learned' and ext_err:
            self.last_recipe = None
            self.policy_provenance = dict(
                available=False, verified=False, reason=ext_err,
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key),
                recording_consistency='asset_unavailable', source='policy_asset_error',
            )
            self._save_branch_state()
            return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))
        chk = validate_policy_provenance(
            self.m, self.samples[start_tick], rec_use, self.controls,
            start_tick=start_tick, steps=steps, expected_final_qpos=expected_qpos,
        )
        if chk['verified']:
            from hidden.controller_audit import describe_controller_spec, policy_fingerprint as _pfp
            if rec_use.get('mode') == 'learned':
                from hidden.learned_policy import canonicalize_learned_recipe
                rec_use, _ = canonicalize_learned_recipe(rec_use, self.m, external_policies=self.external_policies)
            spec_meta = describe_controller_spec(self.m, rec_use)
            src_id = dict(
                mode=rec_use['mode'],
                policy_fingerprint=_pfp(rec_use),
                **({
                    'policy_id': spec_meta.get('policy_id'),
                    'policy_name': spec_meta.get('policy_name'),
                    'algorithm': spec_meta.get('algorithm'),
                    'architecture': spec_meta.get('architecture'),
                    'weights_sha256': spec_meta.get('weights_sha256'),
                    'channel_digest': spec_meta.get('channel_digest'),
                    'source': spec_meta.get('source'),
                    'frame_skip': spec_meta.get('frame_skip'),
                    'phase_offset': spec_meta.get('phase_offset'),
                    'control_hz': spec_meta.get('control_hz'),
                    'runtime': spec_meta.get('runtime'),
                } if rec_use['mode'] == 'learned' else {}),
            )
            self.last_recipe = dict(rec_use) if start_tick == 0 else None
            self.policy_provenance = dict(
                available=True, verified=True, reason=None,
                recipe=dict(rec_use), policy_fingerprint=_pfp(rec_use),
                source_identity=src_id,
                recording_consistency='trajectory_consistent',
                verification_scope='trajectory_consistent',
                start_tick=start_tick, steps=steps, key=int(self.key),
                source='restored_verified',
                max_ctrl_err=chk['max_ctrl_err'], max_qpos_err=chk['max_qpos_err'],
            )
        else:
            self.last_recipe = None
            is_asset_err = bool(chk.get('asset_error'))
            if not is_asset_err and rec_use.get('mode') == 'learned' and 'derived_inputs' not in rec_use:
                from hidden.learned_policy import load_frozen_policy
                if load_frozen_policy(rec_use, self.m).uses_derived_state:
                    chk['reason'] = ('This run was saved by an older version, which gave the policy body positions and '
                                     'sensor values from one step earlier. It still replays, but it cannot be audited. '
                                     'Simulate again to audit it.')
            self.policy_provenance = dict(
                available=False, verified=False, reason=chk['reason'],
                recipe=None, start_tick=start_tick, steps=steps, key=int(self.key),
                recording_consistency='asset_unavailable' if is_asset_err else 'mismatch',
                source='policy_asset_error' if is_asset_err else 'restored_mismatch',
            )
        self._save_branch_state()
        return dict(policy_provenance=self.policy_provenance, frames=list(self.frames.values()))

    def _resolve_audit_inputs(self, q):
        """Resolve exact branch snapshot, horizon, verified recipe, and honest provenance without mutating state."""
        prov = self.policy_provenance
        if q.get('recipe') is not None:
            recipe = dict(q['recipe'])
            start_tick = int(q.get('start', 0))
            steps = int(q.get('steps', max(1, len(self.controls) - start_tick)))
            if start_tick not in self.samples and 0 <= start_tick <= len(self.controls):
                self._reconstruct_prefix_snapshots([start_tick])
            # Never attach an unrelated verified provenance to a custom experiment recipe!
            matches_prov = (
                prov is not None
                and prov.get('verified')
                and prov.get('recipe') == recipe
                and int(prov.get('start_tick', -1)) == start_tick
                and int(prov.get('steps', -1)) == steps
            )
            eff_prov = prov if matches_prov else dict(
                available=True, verified=False, reason='Custom recipe (not verified against recorded timeline).',
                recipe=recipe, start_tick=start_tick, steps=steps, key=int(self.key), source='custom_experiment',
            )
        else:
            require(
                prov is not None and prov.get('available') and prov.get('verified') and prov.get('recipe') is not None,
                (prov.get('reason') if isinstance(prov, dict) and prov.get('reason')
                 else 'Simulate with a controller first so Afterimage captures a verified baseline policy.'),
            )
            recipe = dict(prov['recipe'])
            start_tick = int(q.get('start', prov['start_tick']))
            steps = int(q.get('steps', prov['steps']))
            if start_tick != int(prov['start_tick']):
                raise ValueError(
                    f"Captured controller recipe starts at tick {prov['start_tick']}, not tick {start_tick}. "
                    "Re-simulate from this branch point or audit from the captured start tick."
                )
            if steps != int(prov['steps']):
                raise ValueError(
                    f"Requested audit horizon ({steps} steps) does not match captured controller span ({prov['steps']} steps)."
                )
            eff_prov = prov
        require(type(start_tick) is int and start_tick in self.samples, f'Choose a recorded integration snapshot tick (got {start_tick}).')
        require(type(steps) is int and 1 <= steps <= 6000, f'Audit horizon must be between 1 and 6000 steps (got {steps}).')
        return start_tick, steps, recipe, self.samples[start_tick], eff_prov

    def _recorded_span(self, prov):
        """What was recorded over a captured controller's span. None for a custom experiment."""
        if not prov.get('verified'):
            return None
        a, n = int(prov['start_tick']), int(prov['steps'])
        return dict(ctrl=np.asarray(self.controls[a:a+n]),
                    qpos={t-a:f['qpos'] for t,f in self.frames.items() if a<=t<=a+n})

    def audit_counterfactual(self, q):
        """Run paired Original vs Fixed Replay vs Reactive (+ optional Feedback Handover) audit."""
        from hidden.controller_audit import build_audit_identity, run_counterfactual_audit
        start_tick, steps, recipe, snapshot, eff_prov = self._resolve_audit_inputs(q)
        intervention = q.get('intervention')
        require(isinstance(intervention, dict) and 'body_id' in intervention and 'scale' in intervention,
                'Provide an intervention with body_id and scale.')
        stride = int(q.get('stride', max(1, round(1.0 / (60.0 * float(self.m.opt.timestep))))))
        rules = q.get('rules') or None
        prompt = q.get('prompt')
        handover_tick = int(q['handover_tick']) if q.get('handover_tick') is not None else None
        res = run_counterfactual_audit(
            self.m, snapshot, start_tick, steps, recipe, intervention,
            stride=stride, rules=rules, prompt=prompt,
            handover_tick=handover_tick,
            include_full_traces=bool(q.get('include_full_traces', True)),
            collect_frames=bool(q.get('collect_frames', True)),
            recorded=self._recorded_span(eff_prov),
        )
        res['branch'] = self.branch_id
        res['model_version'] = self.model_version
        res['key'] = int(self.key)
        res['noise_seed'] = self.noise_seed
        res['policy_provenance'] = eff_prov
        res['audit_identity'] = build_audit_identity(
            branch=self.branch_id, model_version=self.model_version, key=int(self.key),
            noise_seed=self.noise_seed,
            start_tick=start_tick, steps=steps, recipe=recipe, rules=rules,
            body_id=int(intervention['body_id']), scale=float(intervention['scale']),
            handover_tick=handover_tick,
        )
        self.last_audit = dict(
            start_tick=start_tick,
            steps=steps,
            intervention=res['intervention'],
            handover_tick=handover_tick,
            noise_seed=self.noise_seed,
            prompt=prompt,
            rules=rules or [],
            divergence=res['divergence'],
            controller_spec=res['controller_spec'],
            audit_identity=res['audit_identity'],
        )
        return res

    def audit_sweep(self, q):
        """Discrete mass sweep reporting all 4 outcome regimes across fixed replay vs reactive feedback."""
        from hidden.controller_audit import DEFAULT_SWEEP_SCALES, build_audit_identity, run_counterfactual_sweep
        start_tick, steps, recipe, snapshot, eff_prov = self._resolve_audit_inputs(q)
        require('body_id' in q, 'Provide body_id for counterfactual sweep.')
        scales = q.get('scales') or list(DEFAULT_SWEEP_SCALES)
        rules = q.get('rules') or None
        res = run_counterfactual_sweep(
            self.m, snapshot, start_tick, steps, recipe, int(q['body_id']), scales, rules=rules,
            recorded=self._recorded_span(eff_prov),
        )
        res['branch'] = self.branch_id
        res['model_version'] = self.model_version
        res['key'] = int(self.key)
        res['noise_seed'] = self.noise_seed
        res['audit_identity'] = build_audit_identity(
            branch=self.branch_id, model_version=self.model_version, key=int(self.key),
            noise_seed=self.noise_seed,
            start_tick=start_tick, steps=steps, recipe=recipe, rules=rules,
            body_id=int(q['body_id']), scale=1.0,
        )
        return res

    def audit_handover_sweep(self, q):
        """Discrete feedback-handover sweep across policy decision timestamps (command substitution)."""
        from hidden.controller_audit import build_audit_identity, run_handover_sweep
        start_tick, steps, recipe, snapshot, eff_prov = self._resolve_audit_inputs(q)
        intervention = q.get('intervention')
        require(isinstance(intervention, dict) and 'body_id' in intervention and 'scale' in intervention,
                'Provide an intervention with body_id and scale.')
        handover_ticks = q.get('handover_ticks')
        rules = q.get('rules') or None
        res = run_handover_sweep(
            self.m, snapshot, start_tick, steps, recipe, intervention,
            handover_ticks=handover_ticks, rules=rules, recorded=self._recorded_span(eff_prov),
        )
        res['branch'] = self.branch_id
        res['model_version'] = self.model_version
        res['key'] = int(self.key)
        res['noise_seed'] = self.noise_seed
        res['audit_identity'] = build_audit_identity(
            branch=self.branch_id, model_version=self.model_version, key=int(self.key),
            noise_seed=self.noise_seed,
            start_tick=start_tick, steps=steps, recipe=recipe, rules=rules,
            body_id=int(intervention['body_id']), scale=float(intervention['scale']),
        )
        return res

    def audit_stability(self, q):
        """Check numerical sensitivity across 1x / 2x / 4x integration frequencies at a frozen controller period."""
        from hidden.controller_audit import DEFAULT_STABILITY_FACTORS, build_audit_identity, run_counterfactual_stability
        start_tick, steps, recipe, snapshot, eff_prov = self._resolve_audit_inputs(q)
        intervention = q.get('intervention')
        require(isinstance(intervention, dict) and 'body_id' in intervention and 'scale' in intervention,
                'Provide an intervention with body_id and scale.')
        factors = tuple(int(f) for f in (q.get('factors') or DEFAULT_STABILITY_FACTORS))
        rules = q.get('rules') or None
        handover_tick = int(q['handover_tick']) if q.get('handover_tick') is not None else None
        res = run_counterfactual_stability(
            self.m, snapshot, start_tick, steps, recipe, intervention,
            factors=factors, rules=rules, handover_tick=handover_tick,
            recorded=self._recorded_span(eff_prov),
        )
        res['branch'] = self.branch_id
        res['model_version'] = self.model_version
        res['key'] = int(self.key)
        res['noise_seed'] = self.noise_seed
        res['audit_identity'] = build_audit_identity(
            branch=self.branch_id, model_version=self.model_version, key=int(self.key),
            noise_seed=self.noise_seed,
            start_tick=start_tick, steps=steps, recipe=recipe, rules=rules,
            body_id=int(intervention['body_id']), scale=float(intervention['scale']),
            handover_tick=handover_tick,
        )
        return res

    def plan_confidence(self, q):
        """Assess a plan from the EXACT branch snapshot (`start` tick + keyframe + PD/schedule).

        Strict evidence binding:
          - If `evidence_id` is omitted (or `nominal_only` is true), runs an explicitly labeled
            `nominal_only` check (`n_total=1`) and NEVER silently reuses prior hidden-mechanism state.
          - If `evidence_id` is provided, requires an exact match to active hidden evidence on the
            current branch, revision, and keyframe; otherwise raises ValueError.
        """
        from hidden.cautious_planner import assess_plan_under_belief
        from hidden.effects import EffectSet
        require(q.get('rules') and q.get('steps'), 'Provide goal rules and steps to assess plan risk.')
        start_tick = int(q.get('start', 0))
        steps = int(q['steps'])
        rules = q['rules']
        recipe = q.get('recipe')
        require(recipe is not None, 'Provide the exact controller recipe to evaluate.')
        evaluated_source = str(q.get('evaluated_source', 'edited_controls'))

        native_verdict = self._native_assess_branch(start_tick, steps, rules, recipe)
        snapshot = self.samples[start_tick]

        req_ev = q.get('evidence_id')
        if req_ev and not q.get('nominal_only'):
            require(
                self._hidden is not None
                and self._hidden['evidence_id'] == str(req_ev)
                and self._hidden['model_version'] == self.model_version
                and self._hidden['branch_id'] == self.branch_id
                and self._hidden['key'] == self.key,
                'Stale or mismatched hidden-mechanism evidence_id. Re-run Check hidden for the current recording and branch.',
            )
            st = self._hidden
            m_use = st['m_fit']
            surv = st['surviving_raw']
            rung = st['rung']
            surp = st['surprise_triggered']
            eq = st['evidence_quality']
            used_ev_id = st['evidence_id']
            n_clips = len(st['clips'])
            clip_digests = [m['digest'] for m in st['clip_metas']]
        else:
            m_use = self.m
            surv = [{'id': 'h_clean', 'weight': 1.0, 'fx': EffectSet()}]
            rung = 1
            surp = False
            eq = 'nominal_only'
            used_ev_id = None
            n_clips = 0
            clip_digests = []

        rep = assess_plan_under_belief(
            m_use, surv, dict(steps=steps, rules=rules), recipe,
            snapshot=snapshot, start_tick=start_tick, native_verdict=native_verdict,
            rung=rung, surprise_triggered=surp, evidence_quality=eq,
            evaluated_source=evaluated_source,
        )
        rep['evidence_id'] = used_ev_id
        rep['n_clips'] = n_clips
        rep['clip_digests'] = clip_digests
        rep['model_version'] = self.model_version
        rep['branch'] = self.branch_id
        rep['key'] = self.key
        return rep

    def dispatch(self, q):
        if q['op']=='capabilities':
            from hidden.cautious_planner import get_hidden_capabilities
            return dict(capabilities=get_hidden_capabilities(), branch=self.branch_id,
                        branches=self._branch_list(), model_version=self.model_version)
        if q['op']=='export_recording':
            return self.export_recording(q)
        if q['op']=='export_demo_fixture':
            return self.export_demo_fixture(q)
        if q['op']=='fit_recording':
            return self.fit_recording(q)
        if q['op']=='apply_fit':
            return self.apply_fit(q)
        if q['op']=='switch_branch':
            return self.switch_branch(q)
        if q['op']=='check_hidden':
            return self.check_hidden(q)
        if q['op']=='run_hidden_test':
            return self.run_hidden_test(q)
        if q['op']=='retrack_hidden':
            return self.retrack_hidden(q)
        if q['op']=='clear_hidden':
            return self.clear_hidden(q)
        if q['op']=='load_policy':
            return self.load_policy(q)
        if q['op']=='restore_policy':
            return self.restore_policy(q)
        if q['op']=='audit_counterfactual':
            return self.audit_counterfactual(q)
        if q['op']=='audit_sweep':
            return self.audit_sweep(q)
        if q['op']=='audit_handover_sweep':
            return self.audit_handover_sweep(q)
        if q['op']=='audit_stability':
            return self.audit_stability(q)
        if q['op']=='plan_confidence':
            return self.plan_confidence(q)
        if q['op']=='plan':
            self.search=None
            self.search=Search(self,q,controller)
            return self.search.batch()
        if q['op']=='more':
            require(self.search is not None,'Start a new search.')
            return self.search.batch()
        if q['op']=='stop':
            self.search=None
            return dict(stopped=True)
        if q['op']=='accept':
            job=self.search
            require(job is not None and job.winner,'No successful candidate.')
            result=self.run(job.start,job.steps,job.winner,q['stride'],goal=job)
            return dict(**result,recipe=job.winner)
        if q['op']=='reset':
            ns = int(q['noise_seed']) if q.get('noise_seed') is not None else None
            return self.reset(q['key'], noise_seed=ns)
        if q['op']=='run':
            return self.run(q['start'],q['steps'],q['controller'],q['stride'])
        if q['op']=='trace':
            out = dict(key=self.key,ctrl=[u.tolist() for u in self.controls])
            if self.noise_seed is not None:
                out['noise_seed'] = self.noise_seed
            if self.calibration is not None:
                out['calibration'] = self.calibration
            if self.policy_provenance is not None:
                out['policy_provenance'] = self.policy_provenance
                if self.policy_provenance.get('available') and self.policy_provenance.get('recipe') is not None:
                    out['controller_recipe'] = self.policy_provenance['recipe']
                    rec = self.policy_provenance['recipe']
                    ext = None
                    if rec.get('source_kind') == 'external':
                        # The file used for this run, which may not be the one loaded last.
                        from hidden.learned_policy import find_external_asset
                        ext = find_external_asset(rec, self.m, self.external_policies)
                    if ext is not None:
                        out['external_policy'] = dict(
                            spec=ext['spec'],
                            weights_npz_b64=ext['weights_npz_b64'],
                        )
            if self.last_audit is not None:
                out['audit'] = self.last_audit
            return out
        if q['op']=='check':
            goal=SimpleNamespace(start=q['start'],rules=q['rules'])
            require(type(goal.start) is int and 0<=goal.start<len(self.controls) and
                    len(self.controls)-goal.start<=6000,'Invalid saved scenario interval.')
            validate(self.m,goal.rules,len(self.controls)-goal.start)
            return verify(self.m,self.key,self.controls,self.samples,self.frames,goal,noise_seed=self.noise_seed)
        raise ValueError('Unknown native operation.')


if __name__=='__main__':
    # Native libraries can write diagnostics to stdout. Keep JSON on a separate descriptor.
    output = os.fdopen(os.dup(1),'w',encoding='utf-8')
    os.dup2(2,1)
    session = None
    for line in sys.stdin:
        try:
            q = json.loads(line)
            if q['op']=='open':
                candidate = Session(q)
                from hidden.learned_policy import list_available_policies
                result = dict(model=describe(candidate.m),name=candidate.name,used=candidate.used,
                              frames=list(candidate.frames.values()),key=-1,
                              available_policies=list_available_policies(candidate.m, external_policies=candidate.external_policies),
                              **(dict(external_policy_error=candidate.external_policy_error) if candidate.external_policy_error else {}))
                session = candidate
            else:
                require(session is not None,'Reopen the MuJoCo model.')
                result = session.dispatch(q)
            message = json.dumps(result, allow_nan=False, separators=(',',':'))
        except Exception as e:
            message = json.dumps(dict(error=str(e)[:400]))
        print(message,file=output,flush=True)
