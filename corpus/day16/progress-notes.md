# Progress notes (Phase 2 + Phase 5)

Tracker: https://claude.ai/artifact/CJc7hgF6yEaWSvp1Z5mqhf

## How I learn best (agreed 2026-12-16)
- One small idea at a time, slowly, with a concrete example and no new terms dropped in. Give the big picture (how the pieces connect) before details.
- After each concept part: 3 questions (easy, medium, hard). After each topic: a 5-question review (2 medium, 3 hard). Questions must only use material already covered.
- When something isn't clear, explain it again from a different angle (analogy, tiny numbers), and ask me to say it back in my own words.
- Code in small runnable steps; predict the output before running.

## Day 15: Phase 2 complete (sessions of 2026-12-13, 14 and 15)

### Done
- Topic 1, how LLM generation works: autoregressive loop, training parallel (teacher forcing) vs generation sequential, EOS / max_tokens, base vs instruct models.
- Topic 2, decoding strategies: temperature, top-k, top-p, implemented in `day1-14/06_gpt.py` `generate(idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None)`. `day1-14/generate.py` uses argparse (`--n --temp --top_k --top_p`) and loads `gpt_big.pt`, so no retraining.
- Topic 3, open models with Hugging Face (`day15/hf_basics.py`, `day15/chat_template.py`):
  - GPT-2 mapped layer by layer to my GPT; differences: fused QKV (`c_attn`), `Conv1D` = Linear, GELU, weight tying. 124,439,808 parameters checked by hand.
  - GPT-2 tokenizer behaviour: space belongs to the next token; capitals and numbers split oddly; Hindi 20 chars → 32 tokens.
  - Sampling on GPT-2: greedy repeats; T 1.5 = word salad; HF applies top_k=50 by default; top-p can't rescue a too-high temperature.
  - My sampling loop matched HF `generate()` exactly; HF ~3.4× faster (KV cache).
  - Base vs instruct: only instruct + ChatML template followed "exactly 2 sentences"; template is Jinja, adds a default system prompt, and implements tool calling as JSON in `<tool_call>` tags.
- Topic 4, LLM APIs (`day15/api_basics.py`, `api_chat.py`, Anthropic SDK, `claude-haiku-5-5`): keys in `.env` (ignored by git); `temperature` rejected (400) for this model; outputs vary in wording, so evaluate by properties; the API is stateless (input 44 → 172 tokens as history is resent); read content blocks by type (ThinkingBlock first). OpenAI comparison skipped for now.
- Topic 5, prompt engineering (`day15/prompt_eval.py`, `extract_json.py`, `reasoning.py`, `reasoning_local.py`, `injection.py`):
  - Sentiment: vague 0/12, clear + tags 11/12 ("Mixed"), few-shot 12/12; naming the failure explicitly beat a soft definition.
  - JSON extraction: casual 0/5 parsed (```json fences, varying keys); strict schema + rules 5/5, 20/20.
  - Reasoning: Haiku 8/8 direct, thinking only where needed; visible-reasoning request refused (`reasoning_extraction`); Qwen 0.5B 2/8 either way, CoT fixed procedures but broke others.
  - Prompt injection: Haiku resisted all 4 attacks, but repeated the spam URL, addressed the wrong person, confirmed a secret exists. Defense in depth.

### Phase 5
- DSA, Group Anagrams (49), solved 2026-12-15: sorted-word key, O(n · k log k); 26-count tuple key O(n · k); lists aren't hashable.
- DSA, Top K Frequent Elements (347), solved 2026-12-15: bucket sort O(n); `[[]] * n` shares one list; heap / `most_common` O(n log k).
- LeetCode solutions are kept out of the mini-gpt repo (`leetcode/` is in `.gitignore`).

### Sampling results, my character GPT (big preset, about 300 chars, fixed seed)
| Setting | Made-up words | Notes |
|---|---|---|
| T 0.5 | ~0 | Correct but repetitive |
| T 1.0 | ~5-6 | Varied, many made-up words |
| T 1.0 + top-k 5 | ~2 | Fewer errors |
| T 1.0 + top-p 0.9 | ~1 | Cleanest |
| T 1.5 | ~7 | Falls apart |
| T 1.5 + top-k 5 | ~3-4 | Partly rescued |

## Day 16: Phase 2 complete (sessions of 2026-12-15 and 2026-12-16)

### Topic 6, tokenization (`day16/byte_pair_encoding.py`, built from scratch)
- Concepts: characters vs words vs subwords; vocabulary size vs sequence length; why UTF-8 bytes (256 starting tokens, never unknown); Unicode code points come from the Unicode table, UTF-8/16/32 are only ways to store them; BPE = repeatedly merge the most frequent adjacent pair; the ordered merges are the tokenizer.
- Code: `get_stats` (count pairs with `zip(ids, ids[1:])`), `merge` (replace a pair, skip 2), training loop → `merges`, `vocab` (id → bytes), `decode`, `encode` (apply merges earliest-learned first, `min` by merge id).
- Results on Tiny Shakespeare, 256 merges (vocab 512): 1,115,394 bytes → 568,210 tokens, 1.96× compression, exact round trip. First merges `'e '`, `'th'`, `'t '`; later `'king'`, `'self'`, `', and '`.
- KING RICHARD line: 35 tokens (characters) → 23 (my BPE) → 12 (GPT-2). Hindi/emoji: no merges, falls back to bytes, round trip still exact. `':'` vs `':\n'`: tokenization depends on what follows.
- No regex pre-tokenization, so spaces attach to the end of words (`'o '`), unlike GPT-2 (`' world'`). Reference: Karpathy's "Let's build the GPT Tokenizer" and minbpe.

### Topic 7, context windows (`day16/context_window.py`, `day16/needle.py`)
- Concepts: the window = how many tokens the model sees at once (my `block_size`); input + output share it. Limits: attention cost ∝ length², fixed position table, model must be trained on long sequences, KV cache grows linearly. Cost in practice: every input token billed on every call; prefill (time to first token) vs decode; prompt caching needs an identical prefix (fixed content first, question last). Lost in the middle. Strategies: sliding window, summarization, retrieval (RAG), map-reduce, combined for long chats (key facts + summary + recent messages). Context vs memory: no memory between calls; app "memory" = stored text put back into the context.
- Hard limit: T = 257 → `IndexError: index out of range` from the position table on CPU; on MPS the out-of-range lookup went unchecked and the 256 × 256 tril mask failed instead. Model and input on different devices → "Placeholder storage has not been allocated on MPS device".
- Code vs weights vs training: importing the GPT class doesn't train (training is under `if __name__ == '__main__'`); shape tests don't need `gpt_big.pt`.
- KV cache vs attention, my model: weights 43.2 MB; T 256 / 512 / 1,024 / 2,048 → KV cache 4.7 / 9.4 / 18.9 / 37.7 MB (×2 per doubling), attention scores per layer 393K / 1.6M / 6.3M / 25.2M (×4 per doubling).
- Needle in a haystack (Haiku, ~23.7K tokens of Shakespeare): a single distinctive needle found at 0/25/50/75/100%; a two-fact needle (Lucio's horse → Bucephalus) 3/3 once the check was fixed (`"bucephalus" in answer.lower()`). One run returned an empty answer, probably thinking used up max_tokens=200. Shakespeare ≈ 2.5 chars/token; 5 calls ≈ $0.012.

### Topics 8 and 9, embeddings and semantic similarity (`day16/semantic_search.py`)
- Concepts (mostly by voice, slowly): an embedding = a list of numbers for a piece of text; token embedding table = rows (tokens) × columns (n_embd "dials", chosen before training); rows start random and are learned weights; similar contexts → similar gradients → close vectors. Token embeddings are fixed; contextual vectors (after the blocks) depend on the sentence; GPT only sees earlier tokens. Sentence embedding = pool token vectors into one row (mean pooling; last token for causal models); averaging is weak on word order and negation. Embedding models are trained contrastively on pairs (in-batch negatives, softmax + cross-entropy over a similarity table; hard negatives). Weights stay frozen at use time; the model only outputs a point; your code compares points.
- RAG pipeline: chunk documents and embed them once → embed the question → fast search by cosine similarity → (optional) cross-encoder reranks the top ~20 → top 3-5 chunks go to the LLM, which writes the answer. The cross-encoder reads question + chunk together and outputs a score; it's slower because nothing can be precomputed.
- Cosine similarity = dot product / lengths; 1 same direction, 0 unrelated, -1 opposite. all-MiniLM-L6-v2 gives 384-dim vectors of length 1, so cosine = dot product, and search over all documents is one matrix multiply.
- Results: password vs reset login 0.623, vs weather 0.112. Search over 40 sentences found answers with no shared words (football game cancelled → match postponed, 0.525). Pasta question matched topic over intent (cooking instruction above restaurants). Opposites scored ≥ 0.80 ("I don't love this phone" 0.854 > paraphrase 0.845; cat/dog reversed 0.991). PCA map: topics cluster; sports most spread out; the rain-postponed match sits between sports and weather. Scores aren't probabilities; no universal threshold.
- Mac NumPy may print false "divide by zero / overflow in matmul" warnings for float32; computing in float64 avoids them.

### Repo, README and LinkedIn
- `sampling-experiments` merged into main. Day 16 work on branch `tokenizer` (renamed from day16-tokenizer); merge into main if not done yet.
- README: added sampling options and results, comparison with GPT-2, BPE tokenizer, context window, and an "Also in this repo" list for day15/ and day16/. Watch for unmatched code fences (they turned the rest of the README into code).
- LinkedIn: part 2 (sampling + GPT-2 check) and part 3 (tokens, context, meaning) post drafts and images made (`mini-gpt-part2.png`, `mini-gpt-part3.png`).

### Bugs hit (lessons)
- Unsaved files: identical outputs with a fixed seed mean the setting isn't reaching the code.
- A default in `def` only applies when the call passes nothing.
- The harness must measure what you think: truncation (max_tokens), refusals (empty content), missing tags, old checks left in (BLUE-HERON vs Bucephalus), case mismatches (`"Bucephalus" in x.lower()` is always False).
- Read API content by block type; optional usage fields can be None; check stop_reason.
- `git push` rejected (non-fast-forward): pull first, never force-push blindly. Commit before pulling. `dquote>` = unclosed quote (Ctrl + C). `q` exits the git viewer. `.DS_Store` belongs in `.gitignore`.

## Open items
- Topic 7 review: 5 questions (2 medium, 3 hard), postponed until after embeddings; plus a short embeddings/similarity review. Only use covered material.
- Day 15 Phase 5: Track 3, explain bias-variance and L1 vs L2 out loud.
- Day 16 Phase 5: Track 2, ML system design framework; DSA, Two Sum (1) and Product of Array Except Self (238).
- Check questions: top-p with p = 0.5 on (0.605, 0.222, 0.082, 0.050, 0.030, 0.011); parameters saved by weight tying in my GPT.
- Fix `api_basics.py` to read text blocks by type.
- Optional: label the PCA map points to confirm the outliers; harder needle test with a distractor horse.

## Next up
- Day 17: RAG part 1, chunk and embed a document set (build on `semantic_search.py`), then part 2 on Day 18, retrieval + generation with citations. Start a new branch from main (e.g. `rag`).
- Optional: Karpathy's "Deep Dive into LLMs like ChatGPT".
- Stretch: load GPT-2's weights into my own GPT class (as in nanoGPT); minbpe exercise (regex split, special tokens, save/load).
