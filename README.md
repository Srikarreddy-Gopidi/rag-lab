# rag-lab

Retrieval-augmented generation (RAG) built step by step: chunking, embeddings, search, cited answers with Claude, evaluation, vector search with IVF, HNSW and pgvector, hybrid search with reranking, and retrieval metrics (recall, precision, MRR).

The documents it searches are the code and notes from my [mini-gpt](https://github.com/Srikarreddy-Gopidi/mini-gpt) project, a GPT built from scratch. So you can ask it things like "Why was my git push rejected?" or "What compression did my BPE tokenizer reach?" and get an answer that cites the exact chunk it came from. Hybrid search and reranking are measured on [SciFact](https://huggingface.co/datasets/BeIR/scifact), a public set of 5,183 science abstracts with an answer key, and checked again on [FiQA](https://huggingface.co/datasets/BeIR/fiqa), 57,638 finance documents.

```
once:          corpus/ → clean → chunk → dedup → embed → index/
per question:  question → embed → score every chunk → top 5 → prompt → Claude Haiku → cited answer
```

![RAG as an open-book exam](docs/RAG_in_a_library.png)

## Layout

| Folder | What's in it |
| --- | --- |
| `rag/` | The reusable pipeline: `load`, `chunking`, `index`, `retrieve`, `prompt`, `answer`, and `config` for paths and settings. Also the Day 20 parts: `scifact`, `bm25`, `hybrid`, `rerank` |
| `scripts/` | `build_index.py` (build the index) and `ask.py` (ask a question) |
| `evals/` | Labelled questions, Hit@3, retrieval metrics (`metrics.py`), answer checks, index checks |
| `experiments/` | One-off studies, named by day: chunking, token limits, IVF, HNSW, pgvector, hybrid search, reranking, retrieval metrics |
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

## Hybrid search and reranking (Day 20)

Search by meaning can miss exact terms, and search by words can miss synonyms. Hybrid search runs both and merges the results, then a slower model rereads the best ones.

```
claim → meaning search (MiniLM) → ranked list ┐
                                              ├→ merge by position → top 20 → reranker → final order
claim → word search (BM25)      → ranked list ┘
```

10 questions over 209 chunks were too few to compare methods, so this part uses SciFact: 5,183 abstracts and 300 test claims, each labelled with the abstracts that support or contradict it. One claim is worth 0.33%, not 10%.

| File | What it does |
| --- | --- |
| `rag/scifact.py` | Load the abstracts, the claims and the answer key (`load_beir` loads any BEIR set by name) |
| `rag/bm25.py` | Word search from scratch: rare words count more, repeats count less and less, short documents get a small boost |
| `rag/hybrid.py` | Merge ranked lists with reciprocal rank fusion: `1 / (60 + rank)` points from each list, added up |
| `rag/rerank.py` | A cross-encoder (`ms-marco-MiniLM-L6-v2`) reads the claim and each abstract together and reorders them |
| `experiments/day20_dense.py` | Meaning search alone, the baseline |
| `experiments/day20_sparse.py` | Word search alone, and which claims each search finds |
| `experiments/day20_hybrid.py` | Both merged, and what merging keeps and loses |
| `experiments/day20_rerank.py` | Rerank hybrid's top 20, with timing |
| `experiments/day20_check.py` | Do the results survive other settings? |

Hit@k = the share of the 300 claims with at least one correct abstract in the top k.

| | Meaning | Words | Hybrid | Hybrid + reranker |
| --- | --- | --- | --- | --- |
| Hit@1 | 0.503 | 0.543 | 0.527 | **0.577** |
| Hit@5 | 0.753 | 0.740 | **0.770** | 0.757 |
| Hit@10 | 0.793 | 0.800 | **0.840** | 0.830 |

- **The two searches tie, but miss different claims.** In the top 10, both found 214, only meaning search found 24, only word search found 26, and neither found 36. That gap is what merging can use.
- **Merging decides who's on the shortlist.** Hybrid kept all 214 shared finds and gained 5 that neither search had in its top 10, but dropped 17 that only one search had found.
- **Reranking decides who's first.** It can't add anything: Hit@20 is 0.880 before and after. It takes about 400 ms per claim on a laptop CPU for 20 abstracts, and it didn't improve Hit@5 or Hit@10.

### What could fool me?

The 60 in the merge and the 20 abstracts to rerank were picked without testing, so `day20_check.py` tries others.

| Merge constant | 1 | 10 | 60 | 200 |
| --- | --- | --- | --- | --- |
| Hybrid Hit@10 | 0.857 | 0.863 | 0.840 | 0.833 |

| Abstracts reranked | Hit@1 | Moved into first place | Knocked out of first place |
| --- | --- | --- | --- |
| 10 | 0.570 | 31 | 18 |
| 20 | 0.577 | 33 | 18 |
| 50 | 0.580 | 35 | 19 |

- Hybrid beats either search alone (about 0.80) at every setting, so the gain isn't a lucky pick.
- The reranker's gain is a net figure: it fixes 33 claims and breaks 18.
- 10 scored best in the merge, but I kept 60. Choosing a setting on the same claims used to report the score would flatter the result. The fair way is to tune on SciFact's train claims and run the test claims once, which is what Day 21 does.

```bash
python -m rag.bm25                      # toy example, 4 tiny documents
python -m experiments.day20_dense       # the first run embeds the abstracts and saves them in index/
python -m experiments.day20_sparse
python -m experiments.day20_hybrid
python -m experiments.day20_rerank      # about 2 minutes on CPU
python -m experiments.day20_check       # about 5 minutes on CPU
```

The reranker runs on the CPU because it ran out of memory on the Mac's GPU. `scripts/ask.py` still uses meaning search only; hybrid search isn't connected to it yet.

## Retrieval metrics (Day 21)

Hit@k gives the same tick for finding one correct document or all of them, and doesn't care about order inside the top k. Three metrics fill those gaps. Each is worked out per question, then averaged.

| Metric | Question it answers | How |
| --- | --- | --- |
| Recall@k | How much of what's correct did I find? | correct in top k / all correct |
| Precision@k | How much of what I returned is correct? | correct in top k / k |
| MRR@k | How high is the first correct result? | 1 / its place, or 0 if it isn't in the top k |

| File | What it does |
| --- | --- |
| `evals/metrics.py` | The three metrics from scratch, with small examples checked by hand |
| `experiments/day21_metrics.py` | Score the four Day 20 searches |
| `experiments/day21_tune_c.py` | Choose the merge constant on SciFact's 809 train claims, then check it on test |
| `experiments/day21_compare.py` | Count the claims the new constant helps and hurts |
| `experiments/day21_fiqa.py` | Repeat the comparison on FiQA |

### SciFact (300 test claims)

| | Recall@10 | Recall@20 | Precision@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| Meaning | 0.783 | 0.837 | 0.088 | 0.605 |
| Words | 0.782 | 0.823 | 0.087 | 0.634 |
| Hybrid | **0.825** | **0.869** | **0.093** | 0.638 |
| Hybrid + reranker | 0.814 | **0.869** | 0.091 | **0.658** |

- **Merging improves the catch, reranking improves the order.** The reranker raises MRR but can't change recall@20, because it only reorders those 20. Recall@10 drops slightly, since a few correct abstracts slip below place 10.
- **Precision@10 says little here.** Most claims have one correct abstract, so even a perfect search averages only about 0.11.

### Choosing the merge constant fairly

Picked by recall@20 on the train claims, because the merge's job is to fill the 20 places the reranker reads.

| Merge constant | 1 | 5 | 10 | 20 | 60 | 100 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train recall@20 | 0.884 | 0.887 | 0.891 | **0.896** | 0.886 | 0.881 | 0.878 |

On the test claims, 20 scores 0.893 and 60 scores 0.869. An average can hide a lot, so `day21_compare.py` counts claim by claim: 20 is better on 8, worse on 0 and the same on 292. The gain is small but consistent.

### Does it hold on other data? (FiQA, 648 questions)

| | Recall@10 | Recall@20 | Precision@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| Meaning | 0.441 | 0.520 | **0.104** | **0.445** |
| Words | 0.300 | 0.360 | 0.067 | 0.289 |
| Hybrid, constant 60 | 0.431 | 0.520 | 0.099 | 0.420 |
| Hybrid, constant 20 | **0.448** | **0.534** | 0.103 | 0.428 |

- **Hybrid isn't always better.** Meaning search is far ahead of word search on FiQA, probably because people ask in everyday words that the answers don't repeat. The merge trusts both lists equally, so the weaker one drags MRR down.
- **20 still beats 60**, on 47 questions against 26, a less clear win than on SciFact.
- **Measure on data that looks like yours.** The best search on one dataset wasn't the best on the other. The reranker hasn't been tried on FiQA yet.

`merge()` still defaults to 60, so the Day 20 numbers can be reproduced.

```bash
python -m evals.metrics                 # small examples
python -m experiments.day21_metrics     # about 2 minutes, nearly all of it reranking
python -m experiments.day21_tune_c
python -m experiments.day21_compare
python -m experiments.day21_fiqa        # the first run embeds 57,638 documents, about 5 minutes on CPU
```

Embedding FiQA ran out of memory on the Mac's GPU, so it runs on the CPU, in pieces of 5,000 documents that are saved as they finish. After a crash, the same command carries on from the last finished piece.

## Not tracked by git

`.env`, the built index (`index/`) and answer logs (`evals/logs/`).

## License

MIT.
