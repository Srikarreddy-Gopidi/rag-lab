"""Retrieve → prompt → Claude Haiku → answer with citations."""
from functools import lru_cache

from rag.prompt import SYSTEM, build_prompt
from rag.retrieve import retrieve

MODEL = "claude-haiku-5-5"


@lru_cache(maxsize=1)
def client():
    import anthropic
    from dotenv import load_dotenv
    load_dotenv()                     # reads ANTHROPIC_API_KEY from .env
    return anthropic.Anthropic()


def answer(question: str, k: int = 5):
    """Returns (text, results, stop_reason)."""
    results = retrieve(question, k=k)
    response = client().messages.create(
        model=MODEL,
        max_tokens=1000,              # room for thinking + answer
        system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, results)}],
    )
    text = "".join(b.text for b in response.content if b.type == "text")   # read by block type
    return text, results, response.stop_reason
