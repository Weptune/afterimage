"""Fit the small prefix head only. Select by validation solves, then validation loss."""
import json
from time import perf_counter

import torch
from decision_study_data import CACHE, OUT, WEIGHTS, HEAD_SEEDS, K, SIZES
from model import np
from afterimage_wm.gen2.decision import DecisionWorldModel, Futures, decision_losses
from afterimage_wm.gen2_live.checkpoint import digest

EPOCHS, BATCH, LR = 24, 32, .001
WEIGHT = dict(hit=1., ranking=1., uncertainty=.1, continuation=.4)


def inputs(split):
    assert split in ('train', 'validation')
    packs, hits, mixed = [], 0, 0
    for nu in (1, 2):
        with np.load(CACHE/f'{split}-{nu}.npz', allow_pickle=False) as f:
            pack = tuple(torch.as_tensor(f[key], device='cuda') for key in
                         ('margins', 'actions', 'contact', 'truth'))
            assert pack[0].shape[1:] == (K, 4) and pack[1].size(-1) == nu
            counts = (pack[-1] >= 0).sum(1)
            hits += int(counts.sum())
            mixed += int(((counts > 0) & (counts < K)).sum())
            packs.append(pack)
    n = sum(len(p[0]) for p in packs)
    assert n == SIZES[split]*8*2
    return packs, dict(banks=n, candidates=n*K, hits=hits, misses=n*K-hits, mixed=mixed)


def objective(net, pack):
    output = net(Futures(*pack[:3], budget=K))
    terms = decision_losses(output, pack[-1])
    return output, sum(WEIGHT[k]*v for k, v in terms.items()), torch.stack(list(terms.values()))


@torch.no_grad()
def validate(net, validation):
    net.eval()
    cost, solved, used, n = 0., 0, 0, 0
    for pack in validation:
        out, loss, _ = objective(net, pack)
        count, selected = out.first_stop()
        true_margin = pack[-1].gather(1, selected.clamp_min(0)[:, None]).flatten()
        solved += int(((selected >= 0) & (true_margin >= 0)).sum())
        n += len(selected)
        cost += float(loss)*len(selected)
        used += int(count.sum())
    return dict(solved=solved, loss=cost/n, meanCandidates=used/n)


def fit(seed, train, validation):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DecisionWorldModel().cuda()
    initial = digest(net.state_dict())
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=5e-5)
    start = perf_counter()
    before = validate(net, validation)
    best, history = None, []
    for epoch in range(1, EPOCHS+1):
        net.train()
        batches = [(p, ix[i:i+BATCH]) for p in train for ix in [rng.permutation(len(p[0]))]
                   for i in range(0, len(ix), BATCH)]
        rng.shuffle(batches)
        losses = []
        for pack, idx in batches:
            indices = torch.as_tensor(idx, device='cuda')
            optimizer.zero_grad(set_to_none=True)
            _, loss, terms = objective(net, tuple(x.index_select(0, indices) for x in pack))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(terms.detach())
        schedule.step()
        metrics = validate(net, validation)
        assert np.isfinite(metrics['loss'])
        row = dict(epoch=epoch, trainTerms=torch.stack(losses).mean(0).tolist(), **metrics)
        history.append(row)
        key = (-metrics['solved'], metrics['loss'])
        if best is None or key < best:
            best, chosen = key, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch in (1, 6, 12, 18, EPOCHS):
            print(seed, epoch, metrics, round(perf_counter()-start, 1), flush=True)
    assert digest(state) != initial
    torch.save(state, WEIGHTS/f'head-{seed}.pt')
    return dict(seed=seed, initial=initial, weights=digest(state), selected=chosen,
                before=before, history=history, seconds=perf_counter()-start)


def main():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    train, counts = inputs('train')
    val, val_counts = inputs('validation')
    report = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, lr=LR,
                  batch=BATCH, epochs=EPOCHS, weights=WEIGHT, train=counts, validation=val_counts, runs=[])
    print(counts, val_counts, flush=True)
    for seed in HEAD_SEEDS:
        report['runs'].append(fit(seed, train, val))
        report['peakMiB'] = torch.cuda.max_memory_allocated()/2**20
        (OUT/'training.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
