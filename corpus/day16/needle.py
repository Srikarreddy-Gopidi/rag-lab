from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"

haystack = open("input.txt", encoding="utf-8").read()[:60_000]
NEEDLE_1 = "\nLUCIO:\nMy horse, good sir, is called Bucephalus.\n"
NEEDLE_2 = "\nPROVOST:\nThe vault shall open only to the name of Lucio's horse.\n"
QUESTION = "Which word opens the vault? Reply with the word only."

def insert_at(text, frac, needle):
    """Insert the needle at the end of the line nearest to `frac` of the way through."""
    pos = int(len(text) * frac)
    nl = text.find("\n", pos)
    if nl == -1:                      # no newline after pos: put it at the very end
        nl = len(text)
    return text[:nl] + needle + text[nl:]

total_in = 0
for frac in [0.25, 0.5, 0.75]:
    doc = insert_at(haystack, 0.25, NEEDLE_1)
    doc = insert_at(doc, frac, NEEDLE_2)
    prompt = f"<document>\n{doc}\n</document>\n\n{QUESTION}"
    resp = client.messages.create(model=MODEL, max_tokens=200,
                                  messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "refusal":
        answer = "[REFUSED]"
    else:
        answer = "".join(b.text for b in resp.content if b.type == "text").strip()
    found = "bucephalus" in answer.lower()  
    total_in += resp.usage.input_tokens
    print(f"needle at {frac:>4.0%} | input tokens {resp.usage.input_tokens:,} | "
          f"found: {found} | answer: {answer[:60]!r}")

print(f"\ntotal input tokens: {total_in:,}")