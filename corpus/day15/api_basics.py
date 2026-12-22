from dotenv import load_dotenv
import anthropic

load_dotenv()                      # loads ANTHROPIC_API_KEY from .env
client = anthropic.Anthropic()     # reads the key from the environment, so it never appears in code

MODEL = "claude-haiku-5-5"

resp = client.messages.create(
    model=MODEL,
    max_tokens=200,
    system="You are a concise tutor.",
    messages=[
        {"role": "user", "content": "Explain overfitting to a 10-year-old in exactly 2 sentences."},
    ],
)

print(resp.content[0].text)
print("\nstop_reason:", resp.stop_reason)
print("input tokens:", resp.usage.input_tokens)
print("output tokens:", resp.usage.output_tokens)
print("\n--- full response object ---")
print(resp)