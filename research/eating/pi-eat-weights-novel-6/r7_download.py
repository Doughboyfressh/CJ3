import json, time, hashlib, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from huggingface_hub import snapshot_download

t0 = time.time()
path = snapshot_download(repo_id="HuggingFaceTB/SmolLM-135M")
dt = time.time() - t0
# hashes of weight files
files = {}
for root, _, names in os.walk(path):
    for n in sorted(names):
        p = os.path.join(root, n)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files[os.path.relpath(p, path)] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
out = {"repo": "HuggingFaceTB/SmolLM-135M", "local_path": path,
       "download_s": round(dt, 1), "files": files}
json.dump(out, open("r7_model.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))
print("files:", {k: v["bytes"] for k, v in files.items()})
