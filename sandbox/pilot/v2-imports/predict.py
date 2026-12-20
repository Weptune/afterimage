"""Frozen sandbox inference plus the exact non-neural part of V2."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from afterimage_wm.gen2_live.service import load, predict, graph, array, REPORT
from afterimage_wm.gen2.scene import impulses
from afterimage_wm.gen2.model import ballistic_prior, Program


@torch.inference_mode()
def prior(q):
    s = graph(q['scene'])
    m = len(s.moving)
    shape = (18, m, 3)
    delta = (array(q['observed'], shape) - array(q['nominal'], shape)).cuda()
    u = impulses([q['plan']], s)[0]
    ratio, acc = ballistic_prior(s, delta, u, 1/12)
    props = s.properties.clone()
    props[:, 0] /= ratio
    bias = torch.cat([acc, torch.zeros_like(acc)], -1)
    return Program(s.gravity, props, bias, bias.new_zeros(m,16,14),
                   bias.new_zeros(m,6,16), None).export()


if __name__ == '__main__':
    torch.set_num_threads(2)
    model = load()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    for line in sys.stdin:
        q = json.loads(line)
        assert set(q) == {'scene','observed','nominal','plan'}
        result = predict(model, q)
        result.update(prior=prior(q), device=torch.cuda.get_device_name(),
                      weights=REPORT['weights'], parameters=REPORT['parameters'])
        print(json.dumps(result, allow_nan=False, separators=(',',':')), flush=True)
