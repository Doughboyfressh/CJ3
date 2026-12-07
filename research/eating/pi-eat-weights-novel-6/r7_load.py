import json, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
t0 = time.time()
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", torch_dtype=torch.float32)
model.eval()
dt = time.time() - t0
cfg = model.config
info = {"load_s": round(dt, 1),
        "arch": cfg.architectures, "layers": cfg.num_hidden_layers,
        "hidden": cfg.hidden_size, "heads": cfg.num_attention_heads,
        "kv_heads": getattr(cfg, "num_key_value_heads", None),
        "intermediate": cfg.intermediate_size, "vocab": cfg.vocab_size,
        "max_pos": cfg.max_position_embeddings,
        "params": sum(p.numel() for p in model.parameters())}
print(json.dumps(info, indent=1))
json.dump(info, open("r7_load.json", "w"), indent=1)
# smoke test
for prompt in ["2+3=", "The capital of France is", "1 2 3 4"]:
    ids = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=6, do_sample=False, pad_token_id=tok.eos_token_id)
    print(repr(prompt), "->", repr(tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)))
