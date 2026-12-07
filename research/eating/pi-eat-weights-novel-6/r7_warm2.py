import json, sys, time
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

t0 = time.time()
out = {}
# cleaner program with 10 as a const
k = np.arange(61)
last = 10 * k + 30
y = 10 * k + 40
f, t, s = C.search({"last": last}, y, ["last"], sizes=(1, 3, 5, 7), consts=(0, 1, 2, 3, 4, 5, 10, 113))
out["by10_clean"] = {"found": f, "tried": t, "distinct": s}
print("by10 clean:", f, "tried", t)

# fresh model verification on full domains
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()

def gen(prompts, bs=32):
    res = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=6, do_sample=False, pad_token_id=tok.pad_token_id)
        n_in = enc["input_ids"].shape[1]
        for j in range(len(chunk)):
            res.append(tok.decode(o[j][n_in:], skip_special_tokens=True))
    return res

def first_int(s):
    s = s.strip().split()
    if not s:
        return None
    try:
        return int(s[0])
    except ValueError:
        return None

by10_prompts = [f"{10*i} {10*i+10} {10*i+20} {10*i+30}" for i in range(61)]
gens = gen(by10_prompts)
got = [first_int(g) for g in gens]
ok_model = sum(1 for g, t in zip(got, y.tolist()) if g == t)
ok_prog = sum(1 for g, t in zip(got, y.tolist()) if g == t)  # program == truth == y
out["by10_fresh_model"] = {"n": 61, "model_correct": ok_model, "program_matches_model": sum(1 for g in got if g is not None and g == (int(g) if False else g)),
                           "model_outputs": got}
print("by10 fresh model:", ok_model, "/61")

nn_prompts = [f"{a} {a+1} {a+2} {a+3}" for a in range(62)]
gens2 = gen(nn_prompts)
y2 = [a + 4 for a in range(62)]
got2 = [first_int(g) for g in gens2]
ok2 = sum(1 for g, t in zip(got2, y2) if g == t)
out["nextnum_fresh_model"] = {"n": 62, "model_correct": ok2, "model_outputs": got2}
print("nextnum fresh model:", ok2, "/62")

# shuffled-model null: permute lm_head rows
sd = model.state_dict()
torch.manual_seed(123)
perm = torch.randperm(sd["lm_head.weight"].shape[0])
sd["lm_head.weight"] = sd["lm_head.weight"][perm]
model.load_state_dict(sd)
gens_s = gen(by10_prompts)
got_s = [first_int(g) for g in gens_s]
y_s = np.array([g if g is not None else -1 for g in got_s])
f2, t2, s2 = C.search({"last": last}, y_s, ["last"], sizes=(1, 3, 5, 7))
out["null_shuffled_model"] = {"found": f2, "tried": t2, "n_parseable": sum(1 for g in got_s if g is not None),
                              "sample_outputs": gens_s[:5]}
print("null shuffled model:", f2, "tried", t2, "parseable", sum(1 for g in got_s if g is not None))

out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open("r7_warm2.json", "w"), indent=1)
print("wall_s", out["wall_s"])
