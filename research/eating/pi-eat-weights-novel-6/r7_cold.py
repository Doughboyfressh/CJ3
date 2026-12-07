import json, random, sys, time
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(7)
t0 = time.time()
out = {}

# ---- 1. probe dataset: counting sequences, steps 1/2/5/10 ----
# verification prompts (excluded from probe training):
verify_prompts = set()
for i in range(61):
    verify_prompts.add(f"{10*i} {10*i+10} {10*i+20} {10*i+30}")
for a in range(62):
    verify_prompts.add(f"{a} {a+1} {a+2} {a+3}")

prompts, lasts, nexts = [], [], []
def add_seq(nums):
    s = " ".join(str(n) for n in nums)
    if s in verify_prompts:
        return
    prompts.append(s)
    lasts.append(nums[-1])
    step = nums[1] - nums[0]
    nexts.append(nums[-1] + step)

for _ in range(1200):
    a = random.randint(0, 250)
    add_seq([a, a+1, a+2, a+3])
for _ in range(400):
    a = random.randint(0, 200)
    add_seq([a, a+2, a+4, a+6])
for _ in range(400):
    a = random.randint(0, 300)
    add_seq([a, a+5, a+10, a+15])
for _ in range(400):
    a = random.randint(0, 600)
    add_seq([a, a+10, a+20, a+30])
print("probe dataset n =", len(prompts), flush=True)
out["probe_dataset"] = {"n": len(prompts), "steps": "1/2/5/10 mixed",
                        "excluded_verify_prompts": len(verify_prompts)}

# ---- 2. capture final-position hidden states ----
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()
LAYERS = [0, 5, 10, 15, 20, 25, 29]
H = {L: [] for L in LAYERS}
bs = 32
for i in range(0, len(prompts), bs):
    chunk = prompts[i:i+bs]
    enc = tok(chunk, return_tensors="pt", padding=True)
    with torch.no_grad():
        o = model(**enc, output_hidden_states=True)
    hs = o.hidden_states  # hs[0]=embeddings, hs[l+1]=layer l output
    for L in LAYERS:
        H[L].append(hs[L+1][:, -1, :].numpy().astype(np.float64))
    if (i // bs) % 20 == 0:
        print(f"capture batch {i//bs}/{len(prompts)//bs}", flush=True)
for L in LAYERS:
    H[L] = np.concatenate(H[L], axis=0)
np.savez("r7_hidden.npz", **{f"L{L}": H[L] for L in LAYERS},
         lasts=np.array(lasts), nexts=np.array(nexts), prompts=np.array(prompts))
print("capture done", round(time.time()-t0, 1), "s", flush=True)
out["capture_s"] = round(time.time()-t0, 1)

# ---- 3. probes per layer per digit target ----
lasts_a = np.array(lasts); nexts_a = np.array(nexts)
targets = {
    "last_ones": lasts_a % 10,
    "last_tens": (lasts_a // 10) % 10,
    "last_hundreds": (lasts_a // 100) % 10,
    "next_ones": nexts_a % 10,
    "next_tens": (nexts_a // 10) % 10,
    "next_hundreds": (nexts_a // 100) % 10,
}
probes = {}
for L in LAYERS:
    probes[f"L{L}"] = {}
    for tname, y in targets.items():
        net, acc, ntr, nte = C.train_probe(H[L], y, hidden=128, steps=2000, seed=0, n_classes=10)
        probes[f"L{L}"][tname] = {"heldout_acc": round(acc, 4), "n_train": ntr, "n_test": nte}
        print(f"L{L} {tname}: {acc:.4f}", flush=True)
out["probes"] = probes
json.dump(out, open("r7_cold_probes.json", "w"), indent=1)
print("probes done", round(time.time()-t0, 1), "s", flush=True)
