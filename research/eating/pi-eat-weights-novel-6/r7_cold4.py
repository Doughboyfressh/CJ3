import json, random, sys, time
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(11)
t0 = time.time()
out = {}
d = np.load("r7_hidden.npz", allow_pickle=True)
X5_old, lasts_old = d["L5"], d["lasts"]
print("orig training points:", len(lasts_old), flush=True)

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

# augmentation: step-10 runs with lasts in 500..990, pattern-level only.
# Verification domain is by10 k in 0..60 (starts 0..600, lasts 30..630) and
# nextnum a in 0..61. New points use starts 610..960 (k 61..96, by10-pattern)
# and arbitrary starts 470..960 -- none of them is a verification prompt.
verify_prompts = set()
for i in range(61):
    verify_prompts.add(f"{10*i} {10*i+10} {10*i+20} {10*i+30}")
for a in range(62):
    verify_prompts.add(f"{a} {a+1} {a+2} {a+3}")
new_prompts, new_lasts = [], []
for k in range(61, 97):
    s = f"{10*k} {10*k+10} {10*k+20} {10*k+30}"
    assert s not in verify_prompts
    new_prompts.append(s); new_lasts.append(10*k + 30)
for _ in range(564):
    a = random.randint(470, 960)
    s = f"{a} {a+10} {a+20} {a+30}"
    if s in verify_prompts:
        continue
    new_prompts.append(s); new_lasts.append(a + 30)
print("augmentation points:", len(new_prompts), "lasts range:", min(new_lasts), max(new_lasts), flush=True)
X5_new = capture_L5(new_prompts)
X5_aug = np.concatenate([X5_old, X5_new], axis=0)
lasts_aug = np.concatenate([lasts_old, np.array(new_lasts)])
out["augmentation"] = {"n_new": len(new_prompts), "n_total": len(lasts_aug),
                       "rule": "step-10 runs, starts 610..960 (by10-pattern k 61..96) + arbitrary starts 470..960; verification prompts (by10 k 0..60, nextnum a 0..61) excluded"}

# retrain ONLY the hundreds probe on augmented data
net_h, acc_h, ntr, nte = C.train_probe(X5_aug, (lasts_aug // 100) % 10, hidden=128, steps=2000, seed=0, n_classes=10)
print(f"augmented hundreds probe heldout: {acc_h:.4f}", flush=True)
out["augmented_hundreds_heldout"] = round(acc_h, 4)

# reload ones/tens probes from saved nets
sd = torch.load("r7_oracle_nets.pt")
nets = {"hundreds": net_h}
for tname, y in [("ones", lasts_old % 10), ("tens", (lasts_old // 10) % 10)]:
    net, _, _, _ = C.train_probe(X5_old, y, hidden=128, steps=1, seed=0, n_classes=10)
    net.load_state_dict(sd[tname]); net.eval()
    nets[tname] = net

# re-decode by10 lasts
by10_prompts = [f"{10*i} {10*i+10} {10*i+20} {10*i+30}" for i in range(61)]
true_last = np.array([10*i + 30 for i in range(61)])
true_y = np.array([10*i + 40 for i in range(61)])
H5 = capture_L5(by10_prompts)
dec = {t: C.probe_apply(net, H5) for t, net in nets.items()}
dec_last = 100 * dec["hundreds"] + 10 * dec["tens"] + dec["ones"]
acc = float(np.mean(dec_last == true_last))
out["by10_oracle_augmented"] = {
    "decoded_last_correct": int(np.sum(dec_last == true_last)), "n": 61, "acc": round(acc, 4),
    "per_digit": {"ones": round(float(np.mean(dec["ones"] == true_last % 10)), 4),
                  "tens": round(float(np.mean(dec["tens"] == (true_last // 10) % 10)), 4),
                  "hundreds": round(float(np.mean(dec["hundreds"] == (true_last // 100) % 10)), 4)},
    "failed_k": [int(i) for i in range(61) if int(dec_last[i]) != int(true_last[i])]}
print("by10 oracle (augmented):", acc, "failed_k:", out["by10_oracle_augmented"]["failed_k"], flush=True)

warm2 = json.load(open("r7_warm2.json"))
model_y = np.array(warm2["by10_fresh_model"]["model_outputs"])
f, tried, sig = C.search({"last": dec_last}, model_y, ["last"], sizes=(1, 3, 5, 7),
                         consts=(0, 1, 2, 3, 4, 5, 10, 113))
out["by10_cold_synthesis_augmented"] = {"found": f, "tried": tried, "distinct": sig}
print("by10 cold synthesis (augmented):", f, "tried", tried, flush=True)
if f:
    vals = eval(f["program"], {}, {"last": dec_last})
    out["by10_cold_synthesis_augmented"]["verify_vs_model"] = f"{int(np.sum(vals == model_y))}/61"
    out["by10_cold_synthesis_augmented"]["verify_vs_truth"] = f"{int(np.sum(vals == true_y))}/61"
    print("verify vs model:", int(np.sum(vals == model_y)), "/61; vs truth:", int(np.sum(vals == true_y)), "/61", flush=True)

torch.save({t: nets[t].state_dict() for t in nets}, "r7_oracle_nets_aug.pt")
out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open("r7_cold4.json", "w"), indent=1)
print("wall_s", out["wall_s"])
