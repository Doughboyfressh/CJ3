import json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(2)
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
days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
pairs = []
for _ in range(300):
    i = random.randint(0, 6)
    seq = " ".join(days[(i+k) % 7] for k in range(3))
    pairs.append((seq, days[(i+3) % 7]))
tasks["days"] = pairs
months = ["January","February","March","April","May","June","July","August","September","October","November","December"]
pairs = []
for _ in range(300):
    i = random.randint(0, 11)
    seq = " ".join(months[(i+k) % 12] for k in range(3))
    pairs.append((seq, months[(i+3) % 12]))
tasks["months"] = pairs
words = ["one","two","three","four","five","six","seven","eight","nine","ten"]
pairs = []
for _ in range(300):
    i = random.randint(0, 6)
    seq = " ".join(words[i+k] for k in range(3))
    pairs.append((seq, words[i+3]))
tasks["numwords"] = pairs
pairs = []
for _ in range(200):
    a = random.choice([1, 2, 3, 5])
    seq = f"{a} {a*2} {a*4} {a*8}"
    pairs.append((seq, str(a*16)))
tasks["doubling"] = pairs
pairs = []
for _ in range(300):
    a = random.randint(0, 60)
    pairs.append((f"{a*10} {a*10+10} {a*10+20} {a*10+30}", str(a*10+40)))
tasks["by10"] = pairs
pairs = []
for _ in range(200):
    s = random.choice([0, 1])
    seq = " ".join(str((s+k) % 2) for k in range(4))
    pairs.append((seq, str((s+4) % 2)))
tasks["alternation"] = pairs
# fresh-sample verification of candidate subset: nextnum starts 0..61 only
pairs = []
for _ in range(300):
    a = random.randint(0, 61)
    pairs.append((f"{a} {a+1} {a+2} {a+3}", str(a + 4)))
tasks["nextnum_le61_fresh"] = pairs
# single-digit runs
pairs = []
for _ in range(100):
    a = random.randint(0, 6)
    pairs.append((f"{a} {a+1} {a+2} {a+3}", str(a + 4)))
tasks["nextnum_1digit"] = pairs

t0 = time.time()
results = {}
for name, pairs in tasks.items():
    results[name] = run_task(name, pairs)
print("wall_s", round(time.time() - t0, 1))
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in results.items()},
          open("r7_probe3_summary.json", "w"), indent=1)
json.dump(results, open("r7_probe3.json", "w"), indent=1)
