import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

question = "explain overfitting to a 10 year old in exactly 2 sentences"

def ask(model_name, text, label):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=150, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new_tokens = out[0][enc.input_ids.shape[1]:]           # only what the model added
    print(f"\n[{label}]\n{tok.decode(new_tokens, skip_special_tokens=True)}")
    return tok

# A: base model, GPT-2 (124M)
ask("openai-community/gpt2", question, "A: GPT-2 base, raw question")

# B: base model, Qwen (0.5B)
ask("Qwen/Qwen2.5-0.5B", question, "B: Qwen base, raw question")

# C: instruct model, but the raw question with NO chat template
tok = ask("Qwen/Qwen2.5-0.5B-Instruct", question, "C: Qwen instruct, no template")

# D: instruct model WITH its chat template
messages = [
    {"role": "system", "content": "You are a concise tutor."},
    {"role": "user", "content": question},
]
text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
print("\n--- what the chat template produced ---")
print(text)
ask("Qwen/Qwen2.5-0.5B-Instruct", text, "D: Qwen instruct, with chat template")

# 1. The markers are single special tokens, not split by BPE
print(tok("<|im_start|>").input_ids)        # one ID, not 6+ pieces
print(tok("<|im_end|>").input_ids)

# 2. Where the template comes from: a small Jinja program stored in tokenizer_config.json
print(tok.chat_template)

# 3. What happens with no system message?
print(tok.apply_chat_template([{"role": "user", "content": "Hi"}], tokenize=False, add_generation_prompt=True))