"""Make every numeric table in the paper from the released JSON (NumPy only)."""
from pathlib import Path
import json
import numpy as np
from scripts.summarize_pri_studies import load, make_summary

PATH=Path("paper_ve/pri_results.tex")
def table(head,rows,align=None):
    if align is None: align="l"+"r"*(len(head)-1)
    lines=[r"\begin{center}\small\begin{tabular}{"+align+"}",r"\toprule"," & ".join(head)+r"\\ \midrule"]
    lines.extend(" & ".join(map(str,r))+r"\\" for r in rows)
    return "\n".join(lines+[r"\bottomrule\end{tabular}\end{center}"])

def ci(t):
    lo,hi=t["ci95"]
    return f"{t['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

def main():
    t=load("pri_wm_test");cs=t["conditions"];s=make_summary();ex=s["extra"]
    nums={}
    def macro(key,value):
        nums[key]=str(value)
    def pair(k):return cs["default_cam_on"]["paired_cis"]["pri_wm_minus_"+k]
    macro("Ablation",ci(pair("pri_no_check")))
    macro("DirectGap",ci(pair("neural_cond")))
    groups=cs["default_cam_on"]["causal_subgroups"]
    macro("CloseOpaque",f"{groups['brass_hides']['pri_wm']['c0_early']*100:.1f}")
    macro("CloseFlag",f"{groups['brass_reveals_fam']['pri_wm']['c0_early']*100:.1f}")
    macro("CloseWindow",f"{groups['brass_neutral']['pri_wm']['c0_early']*100:.1f}")
    macro("CloseNew",f"{groups['brass_reveals_unfam']['pri_wm']['c0_early']*100:.1f}")
    hidden=s["two_cover"]["unseen"]["default_cam_on"]
    macro("Joint",f"{100*hidden['PRI-WM-2C']['measures']['joint_correct']['mean']:.1f}")
    macro("JointDirect",f"{100*hidden['Cond-Neural-VAWM-2C']['measures']['joint_correct']['mean']:.1f}")
    macro("JointGap",ci(hidden['Cond-Neural-VAWM-2C']['pri_minus_return']))
    macro("SmudgeGap",ci(s["online"]["bay0_smudge_ood"]["online_minus_static"]["ret"]))
    macro("CleanGap",ci(s["online"]["clean"]["online_minus_static"]["ret"]))
    names=dict(default_cam_on="Default",cam_off_zerolog="Camera and log lost",low_stakes_ood="Low stakes",high_stakes_ood="High stakes",
               cheap_lock_ood="Cheap lock",expensive_reopen_ood="Costly reopen",record_valid_no_jolt="Valid log, no jolt",no_interruption="No interruption")
    rows=[]
    for k,name in names.items():
        p=cs[k]["policies"]
        rows.append([name,*[f"{p[key]['ret']:.2f}" for key in ("pri_wm","pri_no_check","neural_cond")],
                     f"{ex[k]['inrange']['ret']['mean']:.2f}",f"{p['recover_only']['ret']:.2f}",f"{p['verify_and_log']['ret']:.2f}"])
    macro("EconomicsTable",table(["Regime","PRI","Pooled","Direct","Broad","Recover","Log"],rows))
    pols=dict(pri_wm="PRI",pri_no_check="Pooled channel",neural_cond="Conditioned direct",neural_fixed="Fixed direct",
               recover_only="Recover only",verify_and_log="Verify and log",oracle_pri="Privileged reference")
    rows=[]
    for k,name in pols.items():
        p=cs["default_cam_on"]["policies"][k]
        rows.append([name,f"{p['ret']:+.2f}",f"{100*p['defect']:.1f}",f"{p['reopens']:.2f}",f"{p['locks']:.2f}",f"{p['travel']:.2f}",f"{100*p['escalated']:.1f}"])
    for k,name in [("always_early","Always close early"),("always_defer","Always defer"),("always_lock","Always try lock"),("inrange","Broad-price direct")]:
        p={m:v["mean"] for m,v in ex["default_cam_on"][k].items() if m!="seed_return"}
        rows.append([name,f"{p['ret']:+.2f}",f"{100*p['defect']:.1f}",f"{p['reopens']:.2f}",f"{p['locks']:.2f}",f"{p['travel']:.2f}",f"{100*p['escalated']:.1f}"])
    macro("DefaultTable",table(["Controller","Return",r"Def.\,\%","Reopen","Lock","Travel",r"Esc.\,\%"],rows))
    rows=[]
    for k,entry in ex["curve"].items():
        ret=ex["default_cam_on"]["k"+k]
        rows.append([k,f"{2*160*int(k):,}",f"{np.mean(entry['seconds']):.1f}",f"{np.mean(entry['group_mean_channel_l1']):.3f}",ci(ret["ret"])])
    extra_doc=load("pri_extra_baselines_test")
    sec=np.mean([extra_doc["files"][f"inrange_s{i}.pt"]["seconds"] for i in range(3)])
    rows.append(["Broad direct","6,400 rollouts",f"{sec:.1f}",r"\textemdash",ci(ex["default_cam_on"]["inrange"]["ret"])])
    macro("SampleTable",table(["Draws","Training pairs","Seconds","Error","Default return [95\\% CI]"],rows))
    rows=[]
    labels=["PRI","Pooled","Direct","Log","Recover","Ideal sensor"]
    for key,label in zip(hidden,labels):
        v=hidden[key]["measures"]
        rows.append([label,f"{100*v['joint_correct']['mean']:.1f}",ci(v["ret"]),f"{v['defects']['mean']:.3f}",f"{v['reopens']['mean']:.2f}",f"{v['locks']['mean']:.2f}"])
    macro("TwoTable",table(["Controller",r"Both correct (\%)","Return [95\\% CI]","Defects","Reopen","Lock"],rows))
    rows=[]
    for k,label in (( "clean","Clean"),("cover_reveals_unfam","New hardware"),("heavy_noise","Gaussian noise"),
                    ("dim_ood","Dim light"),("bay0_smudge_ood","Grease over bay")):
        entry=s["online"][k]
        rows.append([label,*[f"{entry[name]['ret']['mean']:.2f}" for name in ("static","online","neural_cond","recover_only")],ci(entry["online_minus_static"]["ret"])])
    macro("DriftTable",table(["Shift","Static","Online","Direct","Recover","Online minus static"],rows))
    rows=[]
    for k,name in names.items():
        p=cs[k]["policies"]["pri_wm"]
        rows.append([name,*[f"{p[m]:.2f}" for m in ("defect","reopens","reseats","locks","travel","steps","escalated")]])
    macro("CostTable",table(["Regime","Defect","Reopen","Reseat","Lock","Travel","Steps","Esc."],rows))
    rows=[]
    for group in ("seen","unseen"):
        for key in ("default_cam_on","cam_off_zerolog","high_stakes_ood","cheap_lock_ood"):
            m=s["two_cover"][group][key]
            rows.append([group.title(),names[key],*[f"{v:.2f}" for v in m["PRI-WM-2C"]["per_seed_return"]],
                         ci(m["Cond-Neural-VAWM-2C"]["pri_minus_return"])])
    macro("TwoRegimes",table(["Pairs","Regime","Seed 1","Seed 2","Seed 3","PRI minus direct"],rows))
    rows=[]
    for k,name in names.items():
        vs=cs[k]["per_seed"]["pri_wm"]
        rows.append([name,*[f"{x:.2f}" for x in vs],ci(cs[k]["paired_cis"]["pri_wm_minus_pri_no_check"])])
    macro("SeedsTable",table(["Regime","Seed 1","Seed 2","Seed 3","PRI minus pooled"],rows))
    ind=s["indicator"]
    macro("IndicatorTable",table(["Hardware","Original observer","Local","Local + rotations","Forecast correct"],
        [[name,*[f"{100*ind[k][m]['mean']:.1f}" for m in ("frozen","unaug","rotaug")],f"{100*ind[k]['predicted_correct']:.1f}"]
         for k,name in (("original","Original"),("move_flag","Move flag only"),("change_bezel","Replace bezel only"),("both","Both changes"))]))
    m=np.array([r["values"] for r in load("theory_verification")["rows"]]).reshape(-1,5)
    macro("MaximumRegret",f"{max(m[:,2]):.2f}")
    macro("MedianBound",f"{np.median(m[:,1]):.2f}")
    macro("BroadDefault",f"{ex['default_cam_on']['inrange']['ret']['mean']:.2f}")
    macro("StaticDefault",f"{cs['default_cam_on']['policies']['pri_wm']['ret']:.2f}")
    macro("DirectDefault",f"{cs['default_cam_on']['policies']['neural_cond']['ret']:.2f}")
    PATH.write_text("\n".join(r"\newcommand{\PRI"+k+"}{"+v+"}" for k,v in nums.items())+"\n",encoding="utf8")

if __name__=="__main__":
    main()
