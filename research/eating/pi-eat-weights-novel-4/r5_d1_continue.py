"""Round 5 Direction 1b — donor continuation (bounded attempt).

donor_s2 is 0.9999, not 1.0, so program-vs-donor can never be 1.0.
Attempt: continue layer-2 training (layer 1 frozen, same fixed
train/test sets as d1_curriculum.train_stage2, seed 999) for up to
1500 steps, early stop at test 1.0 on the 20k set. If it reaches 1.0,
save donor_s2_cont.pt and verify the Direction-1 composed program
(from r5_d1.json) against the continued donor on all triples. If it
does not reach 1.0, report the best test acc and keep the truth-based
accounting from Direction 1 (program vs TRUE function at 100%).
"""
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

import r5_common as C

torch.set_num_threads(2)
t0 = time.time()
res = {}
logf = open("r5_d1_cont.log", "w")


def log(msg):
    print(msg, flush=True)
    logf.write(msg + "\n")
    logf.flush()


two, ck = C.load_s2()
P = C.P
# same fixed sets as train_stage2 (seed 999)
torch.manual_seed(1)
random.seed(1)
g = torch.Generator().manual_seed(999)
n_train = 30000
a_tr = torch.randint(0, P, (n_train,), generator=g)
b_tr = torch.randint(0, P, (n_train,), generator=g)
c_tr = torch.randint(0, P, (n_train,), generator=g)
y_tr = ((a_tr + b_tr) % P + c_tr) % P
a_te = torch.randint(0, P, (20000,), generator=g)
b_te = torch.randint(0, P, (20000,), generator=g)
c_te = torch.randint(0, P, (20000,), generator=g)
y_te = ((a_te + b_te) % P + c_te) % P


def acc(a, b, c, y):
    two.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(a), 4096):
            preds.append(two(C.d1.xy(a[i:i + 4096], b[i:i + 4096],
                                     c[i:i + 4096])).argmax(-1))
        pred = torch.cat(preds)
    return (pred == y).float().mean().item()


for mod in (two.tok, two.pos, two.attn1, two.ln1, two.mlp1, two.ln2):
    for p_ in mod.parameters():
        p_.requires_grad = False
params = [p_ for p_ in two.parameters() if p_.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1.0)
te0 = acc(a_te, b_te, c_te, y_te)
log(f"[cont] starting test acc {te0:.5f} (errors {int((1-te0)*20000)})")
best = te0
reached = None
for step in range(1, 1501):
    two.train()
    idx = torch.randint(0, n_train, (512,))
    opt.zero_grad()
    loss = F.cross_entropy(two(C.d1.xy(a_tr[idx], b_tr[idx], c_tr[idx])),
                           y_tr[idx])
    loss.backward()
    opt.step()
    if step % 250 == 0 or step == 1:
        te = acc(a_te, b_te, c_te, y_te)
        best = max(best, te)
        log(f"[cont] step {step} loss {loss.item():.4f} test {te:.5f} "
            f"errors {int((1-te)*20000)} {time.time()-t0:.0f}s")
        if te >= 1.0:
            reached = step
            break
res["continued_test_acc"] = best
res["reached_1.0_at_step"] = reached
res["steps_run"] = step
if reached is not None:
    torch.save({"state": two.state_dict(), "d": two.d,
                "test_acc": 1.0, "continued_from": "donor_s2.pt"},
               "donor_s2_cont.pt")
    log("[cont] saved donor_s2_cont.pt")
    # verify the Direction-1 composed program against the continued donor
    d1 = json.load(open("r5_d1.json"))
    p1t = (d1["p1"]["found"] or {}).get("program")
    p2t = (d1["p2"]["found"] or {}).get("program")
    if p1t and p2t:
        def ev(prog, env):
            return eval(prog, {"__builtins__": {}},
                        {**env, "np": np})
        aT, bT, cT = C.all_triples()
        y_comp = ev(p2t, {"s": ev(p1t, {"a": aT, "b": bT}), "c": cT})
        y_d = C.out_two(two, torch.tensor(aT), torch.tensor(bT),
                        torch.tensor(cT))
        res["composed_vs_continued_donor_all"] = float(
            np.mean(y_comp == y_d))
        log(f"[cont] composed vs continued donor (all triples): "
            f"{res['composed_vs_continued_donor_all']:.6f}")
    else:
        log("[cont] no composed program in r5_d1.json to verify")
else:
    log(f"[cont] did NOT reach 1.0 in {step} steps; best {best:.5f}")

res["wall_s"] = time.time() - t0
with open("r5_d1_cont.json", "w") as f:
    json.dump(res, f, indent=2)
log(f"[cont] DONE wall {res['wall_s']:.0f}s")
