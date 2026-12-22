"""Train two matched readouts on precomputed public replays. No test model is opened."""
import json
from types import SimpleNamespace
from time import perf_counter

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from motor_study_data import CACHE, OUT, TRAIN, SEEN, SEEDS, SIZES
from v2_adapter import R, np
from afterimage_wm.gen2.motor_context import MotorClip, MotorContextEncoder
from afterimage_wm.gen2_live.service import load, graph, REPORT, digest

BATCH = 32
EPOCHS = 24
LR = .0008
MODES = ('residual', 'direct')


@torch.no_grad()
def inputs(backbone, split):
    packs = []
    for family in TRAIN:
        for actuator in SEEN:
            with np.load(CACHE/f'{split}-{family}-{actuator}.npz', allow_pickle=False) as source:
                starts, tokens = [], []
                for raw in source['geometry']:
                    scene = graph(json.loads(str(raw)))
                    starts.append(scene.start)
                    tokens.append(backbone.prepare(scene)[0])
                assert len(starts) == SIZES[split]
                data = [torch.stack(starts), torch.stack(tokens)]
                for k in ('actions', 'owner', 'parents', 'dt', 'observed', 'nominal',
                          'sensitivity', 'prior', 'support', 'target'):
                    a = source[k]
                    if k in ('observed', 'nominal', 'sensitivity'):
                        a = a @ R
                    dtype = torch.long if k in ('owner', 'parents') else torch.float32
                    data.append(torch.as_tensor(a, device='cuda', dtype=dtype))
                assert all(t.isfinite().all() for t in data)
                packs.append(data)
    return packs


def predict(net, mode, pack, verify=False):
    def single(start, h, *arrays):
        clip = MotorClip(*arrays, local_mass=False)
        out = net(SimpleNamespace(start=start), (h, None), clip, use_prior=mode == 'residual')
        return torch.stack((out.log_mass[0], out.log_gravity, out.log_friction))
    y = torch.vmap(single)(*pack[:-1])
    if verify:
        torch.testing.assert_close(y[0], single(*(x[0] for x in pack[:-1])), atol=2e-5, rtol=1e-4)
    return y


def run(mode, seed, train, validation):
    torch.manual_seed(seed)
    net = MotorContextEncoder().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    batches = SIZES['train']//BATCH
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS*batches*len(train), eta_min=.00004)
    rng = np.random.default_rng(seed)
    best, history = float('inf'), []
    start = perf_counter()
    initial = digest(net.state_dict())
    name = f'{mode}-{seed}'
    for epoch in range(EPOCHS):
        net.train()
        order = [(i, idx) for i in range(len(train))
                 for idx in np.split(rng.permutation(SIZES['train']), batches)]
        rng.shuffle(order)
        losses = []
        for i, idx in order:
            index = torch.as_tensor(idx, device='cuda')
            pack = [x.index_select(0, index) for x in train[i]]
            optimizer.zero_grad(set_to_none=True)
            y = predict(net, mode, pack)
            mask = pack[-2][:, 0]
            loss = (((y-pack[-1])**2)*mask).sum()/mask.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(loss.detach())
        # Training-mode attention avoids a fused inference kernel without vmap support.
        # Dropout is zero, and the modules have no running statistics.
        with torch.no_grad():
            preds = torch.cat([predict(net, mode, p, verify=epoch == 0) for p in validation])
            labels = torch.cat([p[-1] for p in validation])
            masks = torch.cat([p[-2][:, 0] for p in validation])
            val = (((preds-labels)**2)*masks).sum().item()/masks.sum().item()
        assert np.isfinite(val)
        history.append(dict(epoch=epoch+1, train=torch.stack(losses).mean().item(), validation=val))
        if val < best:
            best, chosen = val, epoch+1
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch in (0, 5, 11, 17, EPOCHS-1):
            print(name, epoch+1, history[-1], 'elapsed', round(perf_counter()-start, 1), flush=True)
    assert digest(state) != initial
    net.load_state_dict(state)
    net.eval()
    torch.save(state, CACHE/f'{name}.pt')
    return dict(mode=mode, seed=seed, initial=initial, weights=digest(state), selectedEpoch=chosen,
                validation=best, history=history, seconds=perf_counter()-start)


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    backbone = load()
    manifest = json.loads((OUT/'inputs.json').read_bytes())
    train, val = [inputs(backbone, split) for split in ('train', 'validation')]
    assert len(manifest) == len(train)+len(val)
    report = dict(backbone=REPORT['weights'], device=torch.cuda.get_device_name(), torch=torch.__version__,
                  batch=BATCH, epochs=EPOCHS, lr=LR, train=8*SIZES['train'], validation=8*SIZES['validation'],
                  trainFamilies=TRAIN, trainActuators=SEEN, runs=[])
    path = OUT/'training.json'
    print('Frozen tokens ready', flush=True)
    with sdpa_kernel(SDPBackend.MATH):
        for seed in SEEDS:
            for mode in MODES:
                report['runs'].append(run(mode, seed, train, val))
                report['peakMiB'] = torch.cuda.max_memory_allocated()/2**20
                path.write_text(json.dumps(report, indent=2)+'\n')
            assert report['runs'][-1]['initial'] == report['runs'][-2]['initial']
    assert digest(backbone.state_dict()) == REPORT['weights']


if __name__ == '__main__':
    main()
