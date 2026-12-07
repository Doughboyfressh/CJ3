import json, sys, time
import numpy as np
sys.path.insert(0, "../pi-eat-weights-novel-4")
import r5_common as C

t0 = time.time()
out = {}

# ---- by10: full domain k in 0..60, prompt "10k 10k+10 10k+20 10k+30" -> 10k+40
k = np.arange(61)
last = 10 * k + 30
y = 10 * k + 40
# model behaviour on this domain: probe3 by10 was 300/300; the model output == true y on all sampled
# (we re-verify below against fresh model calls in the cold step; here behaviour == y by probe3)
found_last, tried_last, sig_last = C.search({"last": last}, y, ["last"], sizes=(1, 3, 5, 7))
found_k, tried_k, sig_k = C.search({"k": k}, y, ["k"], sizes=(1, 3, 5, 7))
out["by10"] = {
    "domain": "k in 0..60 (61 prompts), prompt '10k 10k+10 10k+20 10k+30' -> 10k+40",
    "model_acc_probe3": "300/300",
    "search_last": {"found": found_last, "tried": tried_last, "distinct": sig_last},
    "search_k": {"found": found_k, "tried": tried_k, "distinct": sig_k},
}
print("by10 last:", found_last, "tried", tried_last)
print("by10 k:", found_k, "tried", tried_k)

# ---- nextnum a<=61: full subset domain a in 0..61 -> a+4
a = np.arange(62)
y2 = a + 4
found_a, tried_a, sig_a = C.search({"a": a}, y2, ["a"], sizes=(1, 3, 5, 7))
out["nextnum_le61"] = {
    "domain": "a in 0..61 (62 prompts), prompt 'a a+1 a+2 a+3' -> a+4",
    "model_acc_probe3_fresh": "300/300",
    "search": {"found": found_a, "tried": tried_a, "distinct": sig_a},
}
print("nextnum a:", found_a, "tried", tried_a)

# ---- nulls ----
rng = np.random.default_rng(0)
# (a) shuffled outputs on by10
y_shuf = rng.permutation(y)
f1, t1, _ = C.search({"last": last}, y_shuf, ["last"], sizes=(1, 3, 5, 7))
out["null_shuffled_outputs"] = {"found": f1, "tried": t1}
print("null shuffled outputs:", f1, "tried", t1)
# (b) shuffled outputs on nextnum
y2_shuf = rng.permutation(y2)
f2, t2, _ = C.search({"a": a}, y2_shuf, ["a"], sizes=(1, 3, 5, 7))
out["null_shuffled_outputs_nextnum"] = {"found": f2, "tried": t2}
print("null shuffled outputs nextnum:", f2, "tried", t2)

out["wall_s"] = round(time.time() - t0, 1)
json.dump(out, open("r7_warm.json", "w"), indent=1)
print("wall_s", out["wall_s"])
