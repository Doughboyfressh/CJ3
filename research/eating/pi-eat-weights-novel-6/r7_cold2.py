import json, sys, time
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
out = {}
d = np.load("r7_hidden.npz", allow_pickle=True)
lasts = d["lasts"]; nexts = d["nexts"]
# majority-class baselines for honest context
base = {}
for name, y in [("last_ones", lasts % 10), ("last_tens", (lasts // 10) % 10),
                ("last_hundreds", (lasts // 100) % 10), ("next_ones", nexts % 10),
                ("next_tens", (nexts // 10) % 10), ("next_hundreds", (nexts // 100) % 10)]:
    vals, counts = np.unique(y, return_counts=True)
    base[name] = round(float(counts.max() / len(y)), 4)
out["majority_baselines"] = base
print("baselines:", base)

# retrain L5 last-digit probes (earliest layer with all three digits at 1.0 held-out)
X5 = d["L5"]
nets = {}
import os
if os.path.exists("r7_oracle_nets.pt"):
    sd = torch.load("r7_oracle_nets.pt")
    for tname, y in [("ones", lasts % 10), ("tens", (lasts // 10) % 10), ("hundreds", (lasts // 100) % 10)]:
        net, acc, ntr, nte = C.train_probe(X5, y, hidden=128, steps=1, seed=0, n_classes=10)
        net.load_state_dict(sd[tname])
        net.eval()
        acc2 = C.probe_acc_on(net, X5, y)
        nets[tname] = net
        print(f"L5 reload {tname}: full-data acc {acc2:.4f}", flush=True)
        out.setdefault("oracle_retrain", {})[tname] = {"heldout_acc": "reloaded", "full_acc": round(acc2, 4)}
else:
    for tname, y in [("ones", lasts % 10), ("tens", (lasts // 10) % 10), ("hundreds", (lasts // 100) % 10)]:
        net, acc, ntr, nte = C.train_probe(X5, y, hidden=128, steps=2000, seed=0, n_classes=10)
        nets[tname] = net
    print(f"L5 retrain {tname}: heldout {acc:.4f} (n_train {ntr}, n_test {nte})", flush=True)
    out.setdefault("oracle_retrain", {})[tname] = {"heldout_acc": round(acc, 4)}
torch.save({t: nets[t].state_dict() for t in nets}, "r7_oracle_nets.pt")

# capture L5 final-position hidden states for the verification prompts
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()

def capture_L5(prompts, bs=32):
    H = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        H.append(o.hidden_states[6][:, -1, :].numpy().astype(np.float64))
    return np.concatenate(H, axis=0)

# --- by10 oracle ---
by10_prompts = [f"{10*i} {10*i+10} {10*i+20} {10*i+30}" for i in range(61)]
true_last = np.array([10*i + 30 for i in range(61)])
true_y = np.array([10*i + 40 for i in range(61)])
H5 = capture_L5(by10_prompts)
dec = {}
for tname, net in nets.items():
    dec[tname] = C.probe_apply(net, H5)
dec_last = 100 * dec["hundreds"] + 10 * dec["tens"] + dec["ones"]
oracle_acc = float(np.mean(dec_last == true_last))
out["by10_oracle"] = {"decoded_last_correct": int(np.sum(dec_last == true_last)), "n": 61,
                      "acc": round(oracle_acc, 4),
                      "per_digit": {t: round(float(np.mean(dec[t] == (true_last // (100 if t == 'hundreds' else 10 if t == 'tens' else 1)) % 10)), 4) for t in dec}}
print("by10 oracle last acc:", oracle_acc, flush=True)

# model outputs on by10 (from warm2 fresh verification)
warm2 = json.load(open("r7_warm2.json"))
model_y = np.array(warm2["by10_fresh_model"]["model_outputs"])
assert len(model_y) == 61 and np.all(model_y == true_y), "model outputs != truth on by10"
# synthesis: search for program mapping decoded-last -> model output
f, tried, sig = C.search({"last": dec_last}, model_y, ["last"], sizes=(1, 3, 5, 7),
                         consts=(0, 1, 2, 3, 4, 5, 10, 113))
out["by10_cold_synthesis"] = {"found": f, "tried": tried, "distinct": sig}
print("by10 cold synthesis:", f, "tried", tried)
if f:
    prog = f["program"]
    # verify: program(decoded last) == model output on all 61, and == truth
    vals = eval(prog, {}, {"last": dec_last})
    out["by10_cold_synthesis"]["verify_vs_model"] = f"{int(np.sum(vals == model_y))}/61"
    out["by10_cold_synthesis"]["verify_vs_truth"] = f"{int(np.sum(vals == true_y))}/61"
    print("verify vs model:", int(np.sum(vals == model_y)), "/61; vs truth:", int(np.sum(vals == true_y)), "/61")

# --- nextnum<=61 oracle (second slice) ---
nn_prompts = [f"{a} {a+1} {a+2} {a+3}" for a in range(62)]
true_last2 = np.array([a + 3 for a in range(62)])
true_y2 = np.array([a + 4 for a in range(62)])
H5b = capture_L5(nn_prompts)
dec2 = {t: C.probe_apply(net, H5b) for t, net in nets.items()}
dec_last2 = 100 * dec2["hundreds"] + 10 * dec2["tens"] + dec2["ones"]
oracle_acc2 = float(np.mean(dec_last2 == true_last2))
out["nextnum_oracle"] = {"decoded_last_correct": int(np.sum(dec_last2 == true_last2)), "n": 62,
                         "acc": round(oracle_acc2, 4)}
print("nextnum oracle last acc:", oracle_acc2, flush=True)
model_y2 = np.array(warm2["nextnum_fresh_model"]["model_outputs"])
assert len(model_y2) == 62 and np.all(model_y2 == true_y2)
f2, tried2, sig2 = C.search({"last": dec_last2}, model_y2, ["last"], sizes=(1, 3, 5, 7),
                            consts=(0, 1, 2, 3, 4, 5, 10, 113))
out["nextnum_cold_synthesis"] = {"found": f2, "tried": tried2, "distinct": sig2}
print("nextnum cold synthesis:", f2, "tried", tried2)
if f2:
    vals2 = eval(f2["program"], {}, {"last": dec_last2})
    out["nextnum_cold_synthesis"]["verify_vs_model"] = f"{int(np.sum(vals2 == model_y2))}/62"
    out["nextnum_cold_synthesis"]["verify_vs_truth"] = f"{int(np.sum(vals2 == true_y2))}/62"
    print("verify vs model:", int(np.sum(vals2 == model_y2)), "/62; vs truth:", int(np.sum(vals2 == true_y2)), "/62")

out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open("r7_cold2.json", "w"), indent=1)
print("wall_s", out["wall_s"])
