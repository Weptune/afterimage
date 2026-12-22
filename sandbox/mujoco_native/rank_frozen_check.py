"""Verify the original frozen motor readouts before reusing their saved predictions."""
from hashlib import sha256
import json
import torch

from motor_study_eval import OUT, load_models, test_inputs, calibrated, digest, REPORT, np, moving_bodies
from motor_estimators import MODES


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    engines = load_models()
    raw = (OUT/'evaluation.json').read_bytes()
    cases = json.loads(raw)['cases']
    maximum, count = 0., 0
    for index, (case, inputs) in enumerate(zip(cases, test_inputs(), strict=True)):
        meta, base, _, demo, _, _ = inputs
        assert all(case[key] == value for key, value in meta.items()) and case['demo'] == demo.digest()
        ids = moving_bodies(base)
        for row in case['rows']:
            name = row['method']
            if name not in MODES:
                continue
            m, _ = calibrated(name, engines[name, row['seed']], base, demo)
            for key, value in [('mass', m.body_mass[ids]), ('inertia', m.body_inertia[ids]),
                               ('gravity', m.opt.gravity), ('friction', m.geom_friction[:, 0])]:
                maximum = max(maximum, float(np.max(abs(value - row[key]))))
                np.testing.assert_allclose(value, row[key], rtol=1e-6, atol=1e-7)
            count += 1
        if (index+1) % 40 == 0:
            print(index+1, maximum, flush=True)
    report = json.loads((OUT/'training.json').read_bytes())
    for run in report['runs']:
        engine = engines[run['mode'], run['seed']]
        assert digest(engine.encoder.state_dict()) == run['weights']
    assert digest(engine.backbone.state_dict()) == REPORT['weights']
    data = dict(sha256=sha256(raw).hexdigest(), device=torch.cuda.get_device_name(),
                comparisons=count, maxAbsError=maximum)
    dest = OUT.parent/'afterimage-ranking'
    dest.mkdir(exist_ok=True)
    (dest/'frozen.json').write_text(json.dumps(data, indent=2)+'\n')
    print(data)


if __name__ == '__main__':
    main()
