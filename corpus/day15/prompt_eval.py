from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.Anthropic()
MODEL = "claude-haiku-5-5"
LABELS = {"positive", "negative", "neutral"}

# ---- the test set: (review, correct label) ----
TESTS = [
    ("Absolutely love it, works perfectly.", "positive"),
    ("Broke after two days. Never again.", "negative"),
    ("It's a phone case. It holds the phone.", "neutral"),
    ("Oh great, another charger that dies after a week. Fantastic.", "negative"),       # sarcasm
    ("The battery is amazing but the screen scratches if you look at it.", "neutral"),  # mixed, no verdict
    ("Shipping was slow, but honestly the product is worth the wait.", "positive"),     # mixed, with a verdict
    ("Not bad at all.", "positive"),
    ("I wanted to like it. I really did.", "negative"),
    ("Does what it says. Nothing more, nothing less.", "neutral"),
    ("Five stars for the packaging, zero for what was inside.", "negative"),
    ("My kids haven't put it down since Christmas.", "positive"),
    ("Returned it, but only because I ordered the wrong size. Quality seemed fine.", "neutral"),
]

# ---- three prompts ----
def prompt_vague(review):
    return None, f"What do you think about this review? {review}"

def prompt_clear(review):
    system = "You classify the sentiment of product reviews."
    user = (
        "Classify the review as exactly one word: positive, negative, or neutral.\n"
        "neutral means no clear overall feeling, including mixed reviews with no verdict.\n"
        # "Never answer 'mixed'. A review with both good and bad points and no overall verdict is neutral.\n"
        "Reply with only the label.\n\n"
        f"<review>{review}</review>"
    )
    return system, user

EXAMPLES = """<examples>
<review>Great idea, terrible execution. Fell apart in a week.</review> negative
<review>Wow, a blender that can't blend ice. Truly revolutionary.</review> negative
<review>Nice colour, weak motor. Some good, some bad.</review> neutral
<review>Took a while to set up, but now I use it every day.</review> positive
<review>It arrived on Tuesday.</review> neutral
</examples>"""

def prompt_fewshot(review):
    system, user = prompt_clear(review)
    user = EXAMPLES + "\n\n" + user
    return system, user

PROMPTS = {"A: vague": prompt_vague, "B: clear": prompt_clear, "C: few-shot": prompt_fewshot}

# ---- calling the model ----
def call(system, user):
    kwargs = dict(model=MODEL, max_tokens=300, messages=[{"role": "user", "content": user}])
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if b.type == "text").strip()

print(prompt_clear(TESTS[4][0])[1])
# ---- the eval harness ----
for name, build in PROMPTS.items():
    format_ok, correct, misses = 0, 0, []
    for review, expected in TESTS:
        out = call(*build(review))
        label = out.lower().strip(" .!\n")
        if label in LABELS:
            format_ok += 1
            if label == expected:
                correct += 1
                continue
        misses.append((review, expected, out.replace("\n", " ")[:70]))
    print(f"\n=== {name} ===  format OK: {format_ok}/{len(TESTS)}   correct: {correct}/{len(TESTS)}")
    for review, expected, out in misses:
        print(f"  ✗ expected {expected:<8} got: {out!r}\n      review: {review}")