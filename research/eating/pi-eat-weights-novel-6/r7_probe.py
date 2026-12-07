import json, random, time, re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

random.seed(0)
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
            # with left padding, generated tokens follow the full padded input
            gen = o[j][n_in:]
            outs.append(tok.decode(gen, skip_special_tokens=True))
    return outs

def first_token(s):
    s = s.strip()
    if not s:
        return ""
    return s.split()[0]

def run_task(name, pairs, max_new=8):
    prompts = [p for p, _ in pairs]
    gens = gen_batch(prompts, max_new=max_new)
    rows = []
    correct = 0
    for (p, exp), g in zip(pairs, gens):
        got = first_token(g)
        ok = got == exp
        correct += ok
        rows.append({"prompt": p, "expected": exp, "gen": g, "got": got, "ok": ok})
    acc = correct / len(pairs)
    print(f"{name}: {correct}/{len(pairs)} = {acc:.4f}", flush=True)
    return {"task": name, "n": len(pairs), "correct": correct, "acc": acc, "rows": rows}

tasks = {}
# single-digit addition, bare and spaced
pairs = []
for _ in range(300):
    a, b = random.randint(0, 9), random.randint(0, 9)
    pairs.append((f"{a}+{b}=", str(a + b)))
tasks["add1_bare"] = pairs
pairs = []
for _ in range(300):
    a, b = random.randint(0, 9), random.randint(0, 9)
    pairs.append((f"{a} + {b} = ", str(a + b)))
tasks["add1_spaced"] = pairs
# two-digit addition
pairs = []
for _ in range(300):
    a, b = random.randint(10, 99), random.randint(10, 99)
    pairs.append((f"{a}+{b}=", str(a + b)))
tasks["add2_bare"] = pairs
# single-digit subtraction (non-negative)
pairs = []
for _ in range(300):
    a, b = random.randint(0, 9), random.randint(0, 9)
    if b > a: a, b = b, a
    pairs.append((f"{a}-{b}=", str(a - b)))
tasks["sub1_bare"] = pairs
# single-digit multiplication
pairs = []
for _ in range(300):
    a, b = random.randint(0, 9), random.randint(0, 9)
    pairs.append((f"{a}*{b}=", str(a * b)))
tasks["mul1_bare"] = pairs
# copy a word
words = ["apple","river","stone","cloud","brave","quiet","yellow","forest","silver","meadow",
         "candle","bridge","winter","harbor","velvet","marble","orchard","lantern","meadow","prairie"]
pairs = []
for _ in range(200):
    w = random.choice(words)
    pairs.append((f"Repeat the word: {w}\n", w))
tasks["copy_word"] = pairs
# reverse 3 digits
pairs = []
for _ in range(300):
    d = f"{random.randint(100, 999)}"
    pairs.append((f"Reverse {d}:", d[::-1]))
tasks["rev3"] = pairs
# next number in a run
pairs = []
for _ in range(300):
    a = random.randint(0, 90)
    pairs.append((f"{a} {a+1} {a+2} {a+3}", str(a + 4)))
tasks["nextnum"] = pairs
# mod arithmetic in words
pairs = []
for _ in range(200):
    a, b = random.randint(0, 112), random.randint(0, 112)
    pairs.append((f"({a}+{b}) mod 113 =", str((a + b) % 113)))
tasks["mod113"] = pairs

t0 = time.time()
results = {}
for name, pairs in tasks.items():
    results[name] = run_task(name, pairs)
print("wall_s", round(time.time() - t0, 1))
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in results.items()},
          open("r7_probe_summary.json", "w"), indent=1)
json.dump(results, open("r7_probe.json", "w"), indent=1)
