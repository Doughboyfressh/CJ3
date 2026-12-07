import json, sys
import numpy as np
import torch
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C
from transformers import AutoModelForCausalLM, AutoTokenizer

# reload saved oracle nets, decode by10 lasts, find which k fail
d = np.load("r7_hidden.npz", allow_pickle=True)
lasts = d["lasts"]
nets = {}
sd = torch.load("r7_oracle_nets.pt")
for tname, y in [("ones", lasts % 10), ("tens", (lasts // 10) % 10), ("hundreds", (lasts // 100) % 10)]:
    net, _, _, _ = C.train_probe(d["L5"], y, hidden=128, steps=1, seed=0, n_classes=10)
    net.load_state_dict(sd[tname]); net.eval()
    nets[tname] = net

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

by10_prompts = [f"{10*i} {10*i+10} {10*i+20} {10*i+30}" for i in range(61)]
true_last = np.array([10*i + 30 for i in range(61)])
H5 = capture_L5(by10_prompts)
dec = {t: C.probe_apply(net, H5) for t, net in nets.items()}
for i in range(61):
    h_true = (true_last[i] // 100) % 10
    h_dec = int(dec["hundreds"][i])
    if h_dec != h_true:
        print(f"k={i} prompt={by10_prompts[i]!r} true_last={true_last[i]} hundreds true={h_true} decoded={h_dec} "
              f"ones_dec={int(dec['ones'][i])} tens_dec={int(dec['tens'][i])}")
print("total hundreds errors:", int(np.sum(dec["hundreds"] != (true_last // 100) % 10)))
json.dump({"failed_k": [int(i) for i in range(61) if int(dec["hundreds"][i]) != int((true_last[i] // 100) % 10)]},
          open("r7_cold3_diag.json", "w"))
