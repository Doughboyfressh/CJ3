import json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(1)
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()

def gen_batch(prompts, max_new=8, bs=32):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i+bs]
        enc = tok(chunk, return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        for j, p in enumerate(chunk):
            n_in = enc["input_ids"].shape[1]
            outs.append(tok.decode(o[j][n_in:], skip_special_tokens=True))
    return outs

def first_token(s):
    s = s.strip()
    return s.split()[0] if s else ""

def run_task(name, pairs, max_new=8):
    gens = gen_batch([p for p, _ in pairs], max_new=max_new)
    rows, correct = [], 0
    for (p, exp), g in zip(pairs, gens):
        got = first_token(g)
        ok = got == exp
        correct += ok
        rows.append({"prompt": p, "expected": exp, "gen": g, "got": got, "ok": ok})
    print(f"{name}: {correct}/{len(pairs)} = {correct/len(pairs):.4f}", flush=True)
    return {"task": name, "n": len(pairs), "correct": correct, "acc": correct/len(pairs), "rows": rows}

tasks = {}
pairs = []
for _ in range(300):
    a = random.randint(0, 90)
    pairs.append((f"{a} {a+1} {a+2}", str(a + 3)))
tasks["nextnum3"] = pairs
pairs = []
for _ in range(300):
    a = random.randint(0, 90)
    pairs.append((f"{a}, {a+1}, {a+2}, {a+3},", str(a + 4)))
tasks["nextnum_comma"] = pairs
pairs = []
for _ in range(300):
    a = random.randint(0, 21)
    c0 = chr(ord('a') + a)
    seq = " ".join(chr(ord('a') + a + k) for k in range(4))
    tasks.setdefault("alpha", []).append((seq, chr(ord('a') + a + 4)))
pairs = []
for _ in range(300):
    a = random.randint(0, 40)
    pairs.append((f"{a} {a+2} {a+4} {a+6}", str(a + 8)))
tasks["step2"] = pairs
pairs = []
for _ in range(300):
    a, b = random.randint(0, 9), random.randint(0, 9)
    pairs.append((f"1+1=2\n2+3=5\n4+1=5\n{a}+{b}=", str(a + b)))
tasks["add1_fewshot"] = pairs
pairs = []
for _ in range(300):
    a = random.randint(0, 98)
    pairs.append((f"{a} ->", str(a + 1)))
tasks["inc_arrow"] = pairs
pairs = []
for _ in range(200):
    w = random.choice(["apple","river","stone","cloud","brave","quiet","yellow","forest"])
    pairs.append((f"{w} {w} {w}", w))
tasks["copy_rep"] = pairs

t0 = time.time()
results = {}
for name, pairs in tasks.items():
    results[name] = run_task(name, pairs)
print("wall_s", round(time.time() - t0, 1))
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in results.items()},
          open("r7_probe2_summary.json", "w"), indent=1)
json.dump(results, open("r7_probe2.json", "w"), indent=1)
