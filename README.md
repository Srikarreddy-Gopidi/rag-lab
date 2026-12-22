# rag-lab

Retrieval-augmented generation (RAG) built step by step: chunking, embeddings, search, cited answers with Claude, evaluation, and vector search with IVF, HNSW and pgvector.

The documents it searches are the code and notes from my [mini-gpt](https://github.com/Srikarreddy-Gopidi/mini-gpt) project, a GPT built from scratch. So you can ask it things like "Why was my git push rejected?" or "What compression did my BPE tokenizer reach?" and get an answer that cites the exact chunk it came from.

```
once:          corpus/ → clean → chunk → dedup → embed → index/
per question:  question → embed → score every chunk → top 5 → prompt → Claude Haiku → cited answer
```

![RAG as an open-book exam](docs/RAG_in_a_library.png)

## Layout

| Folder | What's in it |
| --- | --- |
| `rag/` | The reusable pipeline: `load`, `chunking`, `index`, `retrieve`, `prompt`, `answer`, and `config` for paths and settings |
| `scripts/` | `build_index.py` (build the index) and `ask.py` (ask a question) |
| `evals/` | Labelled questions, Hit@3, answer checks, index checks |
| `experiments/` | One-off studies, named by day: chunking, token limits, IVF, HNSW, pgvector |
| `corpus/` | A frozen snapshot of the documents being searched |
| `docs/` | Images |

After `pip install -e .`, any script can be run by its path or with an editor's Run button. Without it, run from the repo root with `python -m`, e.g. `python -m experiments.day19_hnsw`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .          # makes rag/, experiments/, scripts/ and evals/ importable from anywhere
```

`scripts/ask.py` and `evals/check_answers.py` call the Claude API and read `ANTHROPIC_API_KEY` from a `.env` file in the repo root (not tracked by git). The pgvector experiments also need Docker.

```bash
python -m scripts.build_index                               # build index/ (about 1 s to embed)
python -m evals.hit_at_k                                    # Hit@3 on 10 labelled questions
python -m scripts.ask "Why was my git push rejected, and what should I do?"
python -m evals.check_answers                               # 10 API calls, about 2 cents
```

Run `build_index` again whenever the corpus, the chunking or the embedding model changes. The index records which model made its vectors, and questions are always embedded with that same model.

## Building the index (Day 17)

| Step | Where | What it does |
| --- | --- | --- |
| Load | `rag/load.py` | Read every `.md` and `.py` file in the corpus folders; skip `.env`, venvs and empty files; strip trailing spaces and extra blank lines |
| Chunk | `rag/chunking.py` | Split markdown by headings first, then split each section on blank line → line → sentence → word and pack the pieces back up to 500 characters |
| Dedup | `rag/chunking.py` | Remove exact duplicate chunks (258 → 209), mostly setup code repeated across the model stages |
| Embed | `scripts/build_index.py` | all-MiniLM-L6-v2, 384 numbers per chunk, scaled to length 1 so cosine similarity is a dot product. Code chunks are labelled with their file path, notes with their heading path |
| Save | `rag/index.py` | `embeddings.npy`, `chunks.jsonl` and `meta.json`, matched by row position |

`experiments/day17_chunking.py` compares fixed-size, recursive and heading-aware chunking. `experiments/day17_tokens.py` checks every chunk fits the model's 256-token limit (the largest is 224 to 255 tokens).

| Run | Hit@3 | Change |
| --- | --- | --- |
| 1 | 6/10 | Headings added to markdown chunks |
| 2 | 8/10 | One wrong label fixed, file paths added to code chunks |

## Answering with citations (Day 18)

`rag/prompt.py` puts the rules in the system prompt and each chunk in a numbered `<source>` tag, with the question last. The rules: use only the sources, cite every claim like `[1]`, and if the sources don't contain the answer, start the reply with `NOT IN SOURCES.` Text inside `<source>` tags is treated as material, never as instructions.

`evals/check_answers.py` runs each test question 5 times and checks that the citations point to real sources, that it cites something (unless it refused), that it refused only when it should have, and that the expected key words are there.

| Question | Retrieval | Answer | Checks |
| --- | --- | --- | --- |
| "Why was my git push rejected, and what should I do?" | Right chunk 1st (0.68, next best 0.26) | Pull first, never force-push blindly, commit before pulling `[1]` | 5/5 |
| "What happens if I give my GPT one more token than it was built for?" | Right chunk 25th (0.23) | `NOT IN SOURCES.`, then what the sources do show | 5/5 |

What I learned:

- **If retrieval misses, the model can't recover.** The second question and the notes mean the same thing but share almost no words.
- **Bunched scores are a warning sign.** The hit had one clear winner; the miss had five scores within 0.07 of each other.
- **Sometimes the test is what's broken.** Two "failures" were correct refusals worded differently. A fixed marker the model must start with fixed it.
- **One run proves little.** The same test passed and failed with no code change, so each question runs 5 times and every answer is logged.

## Vector search: IVF, HNSW and pgvector (Day 19)

Exact search scores the question against every chunk. That's instant for 209 chunks, but 10 million chunks would mean 3.84 billion multiply-adds per question and about 15 GB of vectors in RAM. ANN (approximate nearest neighbour) search checks only the chunks that are probably close, and accepts that it sometimes misses one.

| File | What it does |
| --- | --- |
| `experiments/day19_inverted_file.py` | IVF from scratch: k-means puts the chunks on 8 "shelves", then a search opens only the closest `nprobe` shelves |
| `experiments/day19_hnsw.py` | HNSW with FAISS: a layered graph of nearest "friends", searched with different `ef` (candidate list) sizes |
| `experiments/day19_load_pg.py` | Load the chunks into Postgres with pgvector, one row per chunk |
| `experiments/day19_search_pg.py` | Search in SQL, compare with NumPy, try a file filter |
| `experiments/day19_index_pg.py` | Add an HNSW index inside Postgres and show what happens to filtered searches |
| `experiments/day19_recall_curve.py` | Sweep nprobe and ef, plot recall@5 against cost for both methods, and find the cheapest setting for each target recall |
| `experiments/day19_filtered_recall.py` | Recall of filtered pgvector searches against the exact filtered answer, with and without the iterative scan |

"Found" = how many of the exact top 5 the fast search also returned, averaged over 11 questions.

| Method | Setting | Found / 5 | Dot products |
| --- | --- | --- | --- |
| IVF | nprobe 1 | 2.9 | 33 |
| IVF | nprobe 3 | 4.1 | 80 |
| HNSW | ef 5 | 4.1 | 67 |
| HNSW | ef 10 | 4.6 | 88 |
| HNSW | ef 50 | 5.0 | 178 |
| Exact | all | 5.0 | 209 |

- **k-means found the topics with no labels.** BPE, embeddings, the context window, the API scripts and model code each got their own shelves. Model code was split across three shelves, and topics split like that are where IVF misses.
- **At the same amount of work, HNSW finds more** (4.6 vs 4.1 at about 85 dot products), because it can keep hopping from a so-so start. It costs more memory and builds more slowly.
- At 209 chunks none of this saves much, and NumPy exact search is the right tool. ANN pays off at millions of chunks.

### Same recall, or same speed?

A fair comparison holds one thing fixed. `day19_recall_curve.py` runs each method across its whole dial and draws recall against cost (distance calculations; at 209 chunks, wall-clock time is mostly noise).

![Recall vs cost](docs/recall_curve.png)

| Target recall | IVF | HNSW |
| --- | --- | --- |
| 0.9 | ~132 checks (nprobe 5) | ~87 checks (ef 10) |
| 1.0 | 217, all shelves (more than exact search's 209) | 180 (ef 50) |

At the same recall, HNSW checks about a third fewer chunks. One catch: FAISS builds the HNSW graph with several threads, so results changed between runs (ef 5 gave 0.89, then 0.73) until the build was pinned to one thread with `faiss.omp_set_num_threads(1)`.

### The filter trap

With no index, Postgres checks every row, so results match NumPy exactly. With an HNSW index, the graph picks candidates first and the `WHERE` filter runs after. The BPE question, filtered to `day1-14/` files (which contain no BPE):

| `hnsw.ef_search` | `hnsw.iterative_scan` | Results |
| --- | --- | --- |
| 10 | off | **0**: all 10 candidates were BPE chunks, and the filter removed every one |
| 10 | relaxed_order | 5, same scores as exact search (top 0.272) |
| 40 | off | 5, but only because 40 is a big slice of 209 rows |

Counting results isn't enough, so `day19_filtered_recall.py` also measures recall against the exact filtered answer, over 33 searches (11 questions × 3 folder filters):

| `hnsw.ef_search` | Iterative scan off: returned / recall / empty | Iterative scan on |
| --- | --- | --- |
| 10 | 2.6 / 0.52 / 7 of 33 | 5.0 / 0.99 / 0 |
| 20 | 3.7 / 0.74 / 4 | 5.0 / 0.99 / 0 |
| 40 | 4.4 / 0.87 / 1 | 5.0 / 0.99 / 0 |
| 100 | 5.0 / 1.00 / 0 | 5.0 / 1.00 / 0 |

The graph doesn't know about the filter, so its candidates are often ones the filter throws away. With the iterative scan off, recall drops quietly, with no error. Whatever comes back is right, there's just too little of it. The iterative scan keeps searching until enough rows pass. A raised `ef_search` only works here because 100 is half of 209 rows.

```bash
docker run -d --name pgvec -e POSTGRES_HOST_AUTH_METHOD=trust -p 5432:5432 pgvector/pgvector:pg17
python -m experiments.day19_inverted_file
python -m experiments.day19_hnsw
python -m experiments.day19_load_pg
python -m experiments.day19_search_pg
python -m experiments.day19_index_pg
python -m experiments.day19_recall_curve
python -m experiments.day19_filtered_recall
```

`POSTGRES_HOST_AUTH_METHOD=trust` turns off the password, which is only safe for a database on your own laptop.

## Not tracked by git

`.env`, the built index (`index/`) and answer logs (`evals/logs/`).

## License

MIT.
