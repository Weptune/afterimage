"""Post hoc probes on the existing pilot. Run from repository root, Python with repo on sys.path."""
import json
import numpy as np
import torch
from afterimage.latch_doors import CASES, Case, build, libraries, layout_range
from afterimage.door_world_model import build_model
from scripts.latch_forks import to_tensor

torch.set_num_threads(1)
torch.manual_seed(1729)
path = "runs/latch/s1729-tagged-c24/step-006000.pt"
snap = torch.load(path, map_location="cpu", weights_only=True)
models = {key: build_model("tagged",24).eval() for key in ("trained","random")}
models["trained"].load_state_dict(snap["model"])

def make_batch(layout, verify):
    examples = [build(layout, Case(i,i,0,i), "send_left") for i in (0,1)]
    parts = []
    labels = []
    for case in CASES:
        after = case.occupant(0,True)
        source = np.full(layout.reveal+1, case.lamp)
        source[layout.event:layout.event+2] = case.fault_bay
        source[layout.clue:layout.clue+2] = case.left_at_fault
        source[layout.reveal] = after
        sequence = np.stack([examples[index].inputs[t] for t,index in enumerate(source)])
        if verify:
            original = build(layout,case,"send_left")
            assert np.array_equal(sequence,original.inputs[:layout.reveal+1])
        parts.append(sequence)
        labels.append([case.fault_bay,case.lamp,np.argmax(layout.colors[case.left_at_fault]),
                       np.argmax(layout.colors[after]),case.safe_bay,case.swap])
    return examples[0], np.stack(parts), np.array(labels)

@torch.inference_mode()
def features(model,ep,batch):
    layout = ep.layout
    state = model.initial(to_tensor(batch[:,0]))
    result = {}
    for t in range(layout.reveal+1):
        if t == layout.clue:
            result["preclue_current"] = torch.cat((state.memory,state.latent),1)
            result["preclue_stored_event"] = state.context[:,layout.event,:48]
        if ep.visible[t]:
            frame = to_tensor(batch[:,t])
            state = model.condition(frame,state)
            for name,when in [("lamp",0),("event",layout.event),("clue",layout.clue),("final",layout.reveal)]:
                if t == when:
                    result[name+"_encoder"] = model.encoder(frame)
                    result[name+"_latent"] = state.latent
        if t == layout.reveal:
            result["decision_current"] = torch.cat((state.memory,state.latent),1)
            result["decision_event"] = state.context[:,layout.event,:48]
            result["decision_panel"] = state.context[:,layout.clue,:48]
            result["decision_lamp"] = state.context[:,0,:48]
            assert torch.equal(result["decision_event"], result["event_latent"])
            assert torch.equal(result["decision_panel"], result["clue_latent"])
            result["decision_aligned"] = torch.cat((result["decision_event"], result["decision_panel"],state.latent),1)
            break
        state = model.transition(state,torch.full((len(batch),),int(ep.actions[t]),dtype=torch.long))
    return {key:value.numpy().astype(float) for key,value in result.items()}

def classify(x,y,n):
    # Same ridge penalty and train-only standardization for every measurement.
    z = (x-x[:n].mean(0))/(x[:n].std(0)+1e-8)
    targets = np.eye(y.max()+1)[y[:n]]
    coef = np.linalg.solve(z[:n].T@z[:n]+np.eye(x.shape[1]),z[:n].T@(targets-targets.mean(0)))
    return (z[n:]@coef+targets.mean(0)).argmax(1)

def nonlinear(x,y,n):
    from torch import nn
    z = (x-x[:n].mean(0))/(x[:n].std(0)+1e-8)
    data = torch.tensor(z,dtype=torch.float32)
    labels_tensor = torch.tensor(y,dtype=torch.long)
    scores = []
    for seed in (0,1,2):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1],128),nn.ReLU(),nn.Linear(128,2))
        opt = torch.optim.Adam(net.parameters(),lr=0.001)
        for _ in range(1500):
            idx = torch.randint(n,(128,))
            loss = nn.functional.cross_entropy(net(data[idx]),labels_tensor[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            ok = (net(data).argmax(1)==labels_tensor).float()
            scores.append([float(ok[:n].mean()),float(ok[n:].mean())])
    return scores

train,test = libraries()
layouts = layout_range(7500000,96,train)+layout_range(7100000,48,test)
n = 96*16
labels = []
records = {name:[] for name in models}
for i,layout in enumerate(layouts):
    ep,batch,y = make_batch(layout,i in (0,96,107))
    labels.append(y)
    for name,model in models.items():
        records[name].append(features(model,ep,batch))
labels = np.concatenate(labels)
out = {}
for name,rows in records.items():
    result = {}
    def probe(key,column):
        x = np.concatenate([r[key] for r in rows])
        pred = classify(x,labels[:,column],n)
        result[key+"_"+["side","lamp","panel_color","left_color","safe_bay","swap"][column]] = float((pred==labels[n:,column]).mean())
        return pred
    for key in ("encoder","latent"):
        fault = probe("event_"+key,0)
        probe("lamp_"+key,1)
        panel = probe("clue_"+key,2)
        sign = probe("final_"+key,3)
        choices = np.where(panel==sign,1-fault,fault)
        result[key+"_hand_rule"] = float((choices==labels[n:,4]).mean())
    probe("preclue_stored_event",0)
    probe("decision_lamp",1)
    fault = probe("decision_event",0)
    panel = probe("decision_panel",2)
    sign = probe("final_latent",3)
    result["decision_aligned_rule"] = float((np.where(panel==sign,1-fault,fault)==labels[n:,4]).mean())
    for key in ("decision_current","decision_aligned"):
        result[key+"_mlp_train_test"] = nonlinear(np.concatenate([r[key] for r in rows]),labels[:,4],n)
    for key in ["preclue_current","decision_current"]:
        for col in range(2 if key=="preclue_current" else 6):
            probe(key,col)
    out[name] = result
print(json.dumps(out,indent=2))
with open("runs/latch/independent_probe.json","w") as stream:
    json.dump(out,stream,indent=2)
