from transformers import AutoTokenizer, AutoModelForCausalLM


tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
model.eval()

print("parameters:", sum(p.numel() for p in model.parameters()))
print("context (block_size):", model.config.n_positions)
print("n_embd:", model.config.n_embd)
print("n_head:", model.config.n_head)
print("n_layer:", model.config.n_layer)
print("vocab_size:", tok.vocab_size)
#print(model)

print("\n--- Exercise 2: tokenizer ---")

def show(text):
    ids = tok(text).input_ids
    pieces = [tok.decode([i]) for i in ids]
    print(f"{len(text):>3} chars → {len(ids):>2} tokens | {pieces}")

show("Hello world, tokenization is interesting!")
show("hello world")
show(" Hello world")                  # leading space
show("HELLO WORLD")
show("unbelievably")
show("The year 2026 and 123456789")
show("def generate(self, idx):")
show("KING RICHARD II: Thou art banish'd.")
show("Bonjour, comment allez-vous ?")
show("नमस्ते, आप कैसे हैं?")          # Hindi


import torch
print("\n--- Exercise 3: model ---")
prompt = "the best way to learn machine learning is"
ids = tok(prompt, return_tensors="pt").input_ids

def run(label, **kwargs):
    torch.manual_seed(1337)
    out = model.generate(ids, max_new_tokens=40, pad_token_id=tok.eos_token_id, **kwargs)
    print(f"\n[{label}]\n{tok.decode(out[0])}")

run("greedy",              do_sample=False)
run("T=0.5",               do_sample=True, temperature=0.5, top_k=0)
run("T=1.0",               do_sample=True, temperature=1.0, top_k=0)
run("T=1.5",               do_sample=True, temperature=1.5, top_k=0)
run("T=1.0, top_k=50",     do_sample=True, temperature=1.0, top_k=50)
run("T=1.0, top_p=0.9",    do_sample=True, temperature=1.0, top_k=0, top_p=0.9)
run("T=1.5, top_p=0.9",    do_sample=True, temperature=1.5, top_k=0, top_p=0.9)

import time
from torch.nn import functional as F

print("\n--- Exercise 4: my generate() on GPT-2 ---")

@torch.no_grad()
def my_generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.n_positions:]       # crop to 1024 (your block_size)
        logits = model(idx_cond).logits                      # HF returns an object → .logits
        logits = logits[:, -1, :]

        if temperature == 0:                                 # greedy
            idx_next = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = (cum_probs - sorted_probs) > top_p
                sorted_logits[remove] = float('-inf')
                logits = torch.full_like(logits, float('-inf')).scatter(-1, sorted_idx, sorted_logits)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, idx_next), dim=1)
    return idx


enc = tok("The best way to learn machine learning is", return_tensors="pt")
ids = enc.input_ids

# Test 1: greedy. There's no randomness, so they should match exactly.
mine = my_generate(model, ids, 40, temperature=0)
hf   = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
print("\n[greedy] identical:", torch.equal(mine, hf))
print(tok.decode(mine[0]))

# Test 2: sampling with the same seed and settings.
torch.manual_seed(1337)
mine = my_generate(model, ids, 40, temperature=1.0, top_p=0.9)
torch.manual_seed(1337)
hf   = model.generate(**enc, max_new_tokens=40, do_sample=True, temperature=1.0,
                      top_k=0, top_p=0.9, pad_token_id=tok.eos_token_id)
print("\n[T=1.0, top_p=0.9] identical:", torch.equal(mine, hf))
print("mine:", tok.decode(mine[0]))
print("hf:  ", tok.decode(hf[0]))

# Test 3: speed, 100 tokens each, greedy.
t = time.perf_counter(); my_generate(model, ids, 100, temperature=0)
print(f"\nmine: {time.perf_counter() - t:.1f}s")
t = time.perf_counter(); model.generate(**enc, max_new_tokens=100, do_sample=False, pad_token_id=tok.eos_token_id)
print(f"hf:   {time.perf_counter() - t:.1f}s")