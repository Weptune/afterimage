"""Repeat the original live search, replacing only the neural inference session."""
import argparse
from functools import partial
import json
import numpy as np
import torch

from .fresh_eval import Server, evaluate, verify, LOCAL, DOC, read
from .fresh_report import summarize
from .profile_delivery import OUT
from .check_prefix import summary
from .prefix_session import PrefixSession


def compare(result):
    original = read(DOC/"results.json")
    assert result["meta"]["panel_sha"] == original["meta"]["panel_sha"]
    assert result["meta"]["checkpoint"] == original["meta"]["checkpoint"]
    assert len(result["rows"]) == len(original["rows"])
    for a,b in zip(result["rows"],original["rows"]):
        for key in ("idx","method","repeat","order_sha","success","tried","calls16","calls64","callsFull"):
            assert a.get(key)==b.get(key),(a["idx"],a["method"],key)
    stats = {}
    for label,data in (("original",original),("optimized",result)):
        rows = [x for x in data["rows"] if x["method"]=="response"]
        stats[label] = dict(rank=summary([x["rank_ms"] for x in rows]),
            repeats=[summary([x["rank_ms"] for x in rows if x["repeat"]==i]) for i in range(3)],
            neural=summarize(rows,"64"),
            analytic=summarize([x for x in data["rows"] if x["method"]=="analytic"],"64"))
    return stats


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-attention",action="store_true")
    stock = parser.parse_args().stock_attention
    tag = "" if stock else "-pair"
    torch.set_num_threads(2)
    lock = verify()
    panel = read(DOC/"panel.json")
    folder = LOCAL/("prefix"+tag)
    folder.mkdir(exist_ok=True)
    server = Server()
    try:
        result = evaluate(server,lock,panel,session_factory=partial(PrefixSession,attention=not stock),output=folder)
    finally:
        server.close()
    assert lock==verify() and read(DOC/"panel.json")==panel
    assert np.array_equal(np.load(folder/"orders.npy"),np.load(LOCAL/"orders.npy"))
    stats = compare(result)
    OUT.mkdir(exist_ok=True)
    (OUT/("live"+tag+".json")).write_text(json.dumps(result,indent=2)+"\n")
    (OUT/("comparison"+tag+".json")).write_text(json.dumps(stats,indent=2)+"\n")
    print(stats["optimized"])

