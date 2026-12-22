import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ... paste QUESTIONS, prompt_direct, prompt_reasoning, extract here ...
QUESTIONS = [
    ("A bat and a ball cost $2.20 in total. The bat costs $2.00 more than the ball. "
     "How much does the ball cost, in dollars?", {"0.10", "0.1"}),
    ("Lily pads on a lake double in area every day. They cover the whole lake on day 30. "
     "On which day did they cover half the lake?", {"29", "day 29"}),
    ("8 machines make 8 widgets in 8 minutes. How many minutes would 80 machines take "
     "to make 80 widgets?", {"8"}),
    ("How many times does the letter 'e' appear in the word 'nevertheless'?", {"4"}),
    ("Pens cost $4 for a pack of 3. How much do 27 pens cost in dollars, after 10% off the total?",
     {"32.40", "32.4"}),
    ("If today is Wednesday, what day of the week will it be 100 days from now?", {"friday"}),
    ("Which number is larger: 9.11 or 9.9?", {"9.9"}),
    ("A train leaves at 10:47 and the trip takes 2 hours 38 minutes. What time does it arrive "
     "(24-hour clock, HH:MM)?", {"13:25"}),
]

def prompt_direct(q):
    return (f"{q}\n\nGive only the final answer inside <answer></answer> tags. "
            "Do not show any working.")

def prompt_reasoning(q):
    return (f"{q}\n\nThink it through step by step inside <thinking></thinking> tags, "
            "then give only the final answer inside <answer></answer> tags.")

def extract(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if not m:
        return None
    return m.group(1).strip().lower().replace("$", "").replace(" dollars", "").rstrip(".")

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)
model.eval()

def call_local(prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=800, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = out[0][enc.input_ids.shape[1]:]
    return tok.decode(new, skip_special_tokens=True), len(new)

for name_, build in [("direct", prompt_direct), ("reasoning", prompt_reasoning)]:
    correct, total_tok = 0, 0
    print(f"\n=== Qwen 0.5B, {name_} ===")
    for q, accepted in QUESTIONS:
        text, n = call_local(build(q))
        ans = extract(text)
        ok = ans in accepted
        correct += ok
        total_tok += n
        print(f"  {'✓' if ok else '✗'} got {ans!r:<12} expected {sorted(accepted)[0]!r:<10} ({n:>3} tok)  {q[:45]}...")
        if ans is None:
            print(f"      no <answer> tag; output ENDS: {text[-150:]!r}")
    print(f"  correct: {correct}/{len(QUESTIONS)}   tokens: {total_tok}")