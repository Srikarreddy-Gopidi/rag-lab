import re
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"

# (question, set of accepted answers after normalizing)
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

def call(prompt):
    resp = client.messages.create(model=MODEL, max_tokens=2000,
                                  messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in resp.content if b.type == "text")
    details = resp.usage.output_tokens_details
    thinking = details.thinking_tokens if details else 0
    return text, resp.usage.output_tokens, thinking

def extract(text):
    m = re.search(r"<answer>(.*?)</answer>", text, re.S)
    if not m:
        return None
    return m.group(1).strip().lower().replace("$", "").replace(" dollars", "").rstrip(".")

# for name, build in [("direct", prompt_direct), ("reasoning", prompt_reasoning)]:
#     correct, out_tok, think_tok = 0, 0, 0
#     print(f"\n=== {name} ===")
#     for q, accepted in QUESTIONS:
#         text, o, t = call(build(q))
#         ans = extract(text)
#         ok = ans in accepted
#         correct += ok
#         out_tok += o
#         think_tok += t
#         mark = "✓" if ok else "✗"
#         print(f"  {mark} got {ans!r:<12} expected {sorted(accepted)[0]!r:<10} "
#               f"(output {o:>3} tok, thinking {t:>3})  {q[:45]}...")
#     print(f"  correct: {correct}/{len(QUESTIONS)}   output tokens: {out_tok}   of which thinking: {think_tok}")

resp = client.messages.create(model=MODEL, max_tokens=2000, messages=[{"role": "user", "content": prompt_reasoning(QUESTIONS[0][0])}])
print("stop_reason:", resp.stop_reason)
print("stop_details:", resp.stop_details)
print("content:", resp.content)
print("usage:", resp.usage)