from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"
SYSTEM = "You are a concise tutor."

def call(messages):
    resp = client.messages.create(model=MODEL, max_tokens=1000, system=SYSTEM, messages=messages)
    print("   blocks:", [b.type for b in resp.content], "| stop:", resp.stop_reason, "| thinking tokens:", resp.usage.output_tokens_details.thinking_tokens)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, resp.usage

q1 = "Explain overfitting to a 10-year-old in exactly 2 sentences."
q2 = "What analogy did you just use? Answer in one sentence."

# ---- Part A: two separate calls, no history ----
text1, _ = call([{"role": "user", "content": q1}])
print("[A, turn 1]", text1)
text2, _ = call([{"role": "user", "content": q2}])          # only the new question
print("\n[A, turn 2, NO history]", text2)

# ---- Part B: the same conversation, resending the history ----
messages = [{"role": "user", "content": q1}]
text1, u1 = call(messages)
messages.append({"role": "assistant", "content": text1})    # add the model's reply
messages.append({"role": "user", "content": q2})            # then the follow-up
text2, u2 = call(messages)                                   # send EVERYTHING
print("\n[B, turn 2, WITH history]", text2)
print(f"\ninput tokens: turn 1 = {u1.input_tokens}, turn 2 = {u2.input_tokens}")