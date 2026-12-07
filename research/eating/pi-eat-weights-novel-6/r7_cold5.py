import json, sys, time
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
out = {}
d = np.load("r7_hidden.npz", allow_pickle=True)
# augmented training set: rebuild it (same rule as cold4) from saved pieces
# cold4 did not save the augmented X; rebuild: original + new points (same seed 11)
import random
random.seed(11)
verify_prompts = set()
for i in range(61):
    verify_prompts.add(f"{10*i} {10*i+10} {10*i+20} {10*i+30}")
for a in range(62):
    verify_prompts.add(f"{a} {a+1} {a+2} {a+3}")
new_prompts, new_lasts = [], []
for k in range(61, 97):
    s = f"{10*k} {10*k+10} {10*k+20} {10*k+30}"
    new_prompts.append(s); new_lasts.append(10*k + 30)
for _ in range(564):
    a = random.randint(470, 960)
    s = f"{a} {a+10} {a+20} {a+30}"
    if s in verify_prompts:
        continue
    new_prompts.append(s); new_lasts.append(a + 30)

tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()

def capture(prompts, layers, bs=32):
    H = {L: [] for L in layers}
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model(**enc, output_hidden_states=True)
        for L in layers:
            H[L].append(o.hidden_states[L+1][:, -1, :].numpy().astype(np.float64))
    return {L: np.concatenate(v, axis=0) for L, v in H.items()}

LAYERS = [10, 20]
Hnew = capture(new_prompts, LAYERS)
by10_prompts = [f"{10*i} {10*i+10} {10*i+20} {10*i+30}" for i in range(61)]
true_last = np.array([10*i + 30 for i in range(61)])
true_y = np.array([10*i + 40 for i in range(61)])
Hv = capture(by10_prompts, LAYERS)
warm2 = json.load(open("r7_warm2.json"))
model_y = np.array(warm2["by10_fresh_model"]["model_outputs"])

# reload ones/tens probes per layer? They were trained at L5 only.
# For this test we need ones/tens/hundreds probes at L10 and L20.
# Train all three digits at each layer on augmented data.
for L in LAYERS:
    X_aug = np.concatenate([d[f"L{L}"], Hnew[L]], axis=0)
    lasts_aug = np.concatenate([d["lasts"], np.array(new_lasts)])
    nets = {}
    for tname, y in [("ones", lasts_aug % 10), ("tens", (lasts_aug // 10) % 10),
                     ("hundreds", (lasts_aug // 100) % 10)]:
        net, acc, _, _ = C.train_probe(X_aug, y, hidden=128, steps=2000, seed=0, n_classes=10)
        nets[tname] = net
        print(f"L{L} {tname} heldout: {acc:.4f}", flush=True)
    dec = {t: C.probe_apply(net, Hv[L]) for t, net in nets.items()}
    dec_last = 100 * dec["hundreds"] + 10 * dec["tens"] + dec["ones"]
    acc_o = float(np.mean(dec_last == true_last))
    f, tried, sig = C.search({"last": dec_last}, model_y, ["last"], sizes=(1, 3, 5, 7),
                             consts=(0, 1, 2, 3, 4, 5, 10, 113))
    out[f"L{L}"] = {"oracle_acc": round(acc_o, 4),
                    "failed_k": [int(i) for i in range(61) if int(dec_last[i]) != int(true_last[i])],
                    "synthesis": {"found": f, "tried": tried}}
    print(f"L{L} oracle: {acc_o} failed_k={out[f'L{L}']['failed_k']} synthesis={f}", flush=True)
    if f:
        vals = eval(f["program"], {}, {"last": dec_last})
        out[f"L{L}"]["synthesis"]["verify_vs_model"] = f"{int(np.sum(vals == model_y))}/61"
        out[f"L{L}"]["synthesis"]["verify_vs_truth"] = f"{int(np.sum(vals == true_y))}/61"

out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open("r7_cold5.json", "w"), indent=1)
print("wall_s", out["wall_s"])
