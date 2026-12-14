"""Exact conditional structure of the latch label under the real factor distribution.

Factors: fault side f, door at the left bay when the fault happened l, swap s, lamp m (all
uniform and independent in the full task), and the two doors' dominant colour channels, drawn
without replacement from {red, green, blue}. Observable features computed from them:

  fault          f
  rec_dom        dominant channel of the recorder's door (door l)
  left_dom       dominant channel of the door now on the left (door l XOR s)
  rec_blue, left_blue, rec_red, ...   one-channel indicators of those
  same           rec_dom == left_dom (equivalently s == 0)

For each feature subset, the Bayes-optimal accuracy of predicting the safe bay is computed by
enumeration, under the full distribution and under the mixed curriculum (easy_fault 0.4,
easy_compare 0.3, full 0.3). Linear correlation of the label with each single feature is also
listed. Writes Markdown to stdout.
"""

from collections import defaultdict
from itertools import combinations, permutations, product


def safe_bay(f, l, s):
    jammed = l if f == 0 else 1 - l
    left_now = l ^ s
    return 1 if left_now == jammed else 0      # 0 = left bay safe, 1 = right bay safe


def worlds(schedule):
    pools = {"full": [(f, l, s) for f, l, s in product(range(2), repeat=3)],
             "easy_fault": [(f, l, 0) for f, l in product(range(2), repeat=2)],
             "easy_compare": [(0, l, s) for l, s in product(range(2), repeat=2)]}
    for stage, w in schedule.items():
        for f, l, s in pools[stage]:
            for chans in permutations(range(3), 2):       # dominant channels of door 0 and door 1
                yield w / len(pools[stage]) / 6, dict(f=f, l=l, s=s, chans=chans)


def features(x):
    rec, left = x["chans"][x["l"]], x["chans"][x["l"] ^ x["s"]]
    out = dict(fault=x["f"], rec_dom=rec, left_dom=left, same=int(rec == left))
    for name, ch in (("red", 0), ("green", 1), ("blue", 2)):
        out[f"rec_{name}"], out[f"left_{name}"] = int(rec == ch), int(left == ch)
        out[f"{name}_present"] = int(ch in x["chans"])
    return out


def bayes(schedule, subset):
    table = defaultdict(lambda: [0.0, 0.0])
    for w, x in worlds(schedule):
        key = tuple(features(x)[k] for k in subset)
        table[key][safe_bay(x["f"], x["l"], x["s"])] += w
    total = sum(sum(v) for v in table.values())
    return sum(max(v) for v in table.values()) / total


def corr(schedule, name):
    xs, ys, ws = [], [], []
    for w, x in worlds(schedule):
        xs.append(features(x)[name]); ys.append(safe_bay(x["f"], x["l"], x["s"])); ws.append(w)
    W = sum(ws)
    mx = sum(w * a for w, a in zip(ws, xs)) / W
    my = sum(w * b for w, b in zip(ws, ys)) / W
    cov = sum(w * (a - mx) * (b - my) for w, a, b in zip(ws, xs, ys)) / W
    vx = sum(w * (a - mx) ** 2 for w, a in zip(ws, xs)) / W
    vy = sum(w * (b - my) ** 2 for w, b in zip(ws, ys)) / W
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else 0.0


def main():
    schedules = {"full": {"full": 1.0}, "mixed": {"easy_fault": 0.4, "easy_compare": 0.3, "full": 0.3},
                 "easy_compare only": {"easy_compare": 1.0}}
    subsets = [("fault",), ("rec_dom",), ("left_dom",), ("same",), ("rec_dom", "left_dom"), ("fault", "rec_dom"),
               ("fault", "left_dom"), ("fault", "same"), ("fault", "rec_dom", "left_dom"),
               ("fault", "rec_blue", "left_blue"), ("fault", "rec_red", "left_red"), ("fault", "rec_green", "left_green"),
               ("rec_blue", "left_blue"), ("fault", "rec_blue")]
    print("| Features | " + " | ".join(schedules) + " |")
    print("|---|" + "---:|" * len(schedules))
    for sub in subsets:
        print(f"| {', '.join(sub)} | " + " | ".join(f"{100 * bayes(s, sub):.1f}" for s in schedules.values()) + " |")
    print()
    print("| Single feature | correlation with the label: " + " | ".join(schedules) + " |")
    print("|---|" + "---:|" * len(schedules))
    for name in ("fault", "rec_dom", "left_dom", "same", "rec_blue", "left_blue", "blue_present"):
        print(f"| {name} | " + " | ".join(f"{corr(s, name):+.3f}" for s in schedules.values()) + " |")


if __name__ == "__main__":
    main()
