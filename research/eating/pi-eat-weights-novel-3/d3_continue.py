"""Direction 3 continuation — the first run's early-stop threshold
(>= 0.999) stopped training at step 6,000 with S2 at 0.99966, so the
eaten S2 program matched the donor at 0.99963 instead of 1.0000: the
program is the true function, the DONOR is wrong on ~4 pairs. That is
an artifact of the stopping threshold, not a property of multi-task
learning. Continue training from donor_multi.pt until S2 test == 1.0
(or a step cap), then re-eat all four skills on the improved donor."""
import json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
import importlib.util
spec = importlib.util.spec_from_file_location("d3", "d3_multiskill.py")
d3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d3)
P = d3.P

def main():
    torch.manual_seed(1)
    np.random.seed(1)
    ck = torch.load("donor_multi.pt")
    model = d3.MultiSkill()
    model.load_state_dict(ck["state"])
    a_all = torch.arange(P).repeat_interleave(P)
    b_all = torch.arange(P).repeat(P)
    perm = torch.randperm(len(a_all))
    tr_idx, te_idx = perm[:int(len(a_all) * 0.30)], perm[int(len(a_all) * 0.30):]
    weights = [0.2, 0.2, 0.5, 0.1]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    def acc(skill):
        model.eval()
        with torch.no_grad():
            if skill == 3:
                ks = torch.arange(20)
                x = d3.seqs(3, ks, torch.zeros(20, dtype=torch.long))
                pred = model(x).argmax(-1)
                y = torch.tensor([d3.FACTS[int(k)] for k in ks])
                return (pred == y).float().mean().item()
            preds = []
            for i in range(0, len(te_idx), 4096):
                ch = te_idx[i:i+4096]
                preds.append(model(d3.seqs(skill, a_all[ch], b_all[ch])).argmax(-1))
            pred = torch.cat(preds)
            return (pred == d3.target(skill, a_all[te_idx], b_all[te_idx])).float().mean().item()
    t0 = time.time()
    done = None
    for step in range(1, 6001):
        model.train()
        skill = int(np.random.choice(4, p=weights))
        if skill == 3:
            ks = torch.randint(0, 20, (512,))
            x = d3.seqs(3, ks, torch.zeros(512, dtype=torch.long))
            y = torch.tensor([d3.FACTS[int(k)] for k in ks])
        else:
            idx = tr_idx[torch.randint(0, len(tr_idx), (512,))]
            x = d3.seqs(skill, a_all[idx], b_all[idx])
            y = d3.target(skill, a_all[idx], b_all[idx])
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward(); opt.step()
        if step % 500 == 0:
            a0, a1, a2, a3 = acc(0), acc(1), acc(2), acc(3)
            print(f"[cont] step {step} S0 {a0:.4f} S1 {a1:.4f} S2 {a2:.4f} S3 {a3:.4f} {time.time()-t0:.0f}s", flush=True)
            if a2 >= 1.0 and a0 >= 0.999 and a1 >= 0.999 and a3 >= 0.999:
                done = step; break
    final = {f"S{i}": acc(i) for i in range(4)}
    print(f"[cont] FINAL {final} steps {step} done {done} wall {time.time()-t0:.0f}s", flush=True)
    torch.save({"state": model.state_dict(), "facts": d3.FACTS, "final": final,
                "steps": step, "done_at": done}, "donor_multi2.pt")
    res = {"continued_train": {"final_test": final, "steps": step, "done_at": done}}
    for skill in (0, 1, 2):
        found, tried, n = d3.eat_skill(model, skill)
        res[f"S{skill}"] = {"found": found, "candidates_tried": tried}
        print(f"[eat2] S{skill}: {found}", flush=True)
    res["S3"] = d3.eat_facts(model)
    print(f"[eat2] S3: {res['S3']}", flush=True)
    with open("d3_continue.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2), flush=True)

if __name__ == "__main__":
    main()
