def get_stats(ids):
    """Count every adjacent pair in a list of ids.
    Example: [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    """
    counts = {}
    # your code here
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """Replace every occurrence of `pair` in `ids` with the new token `idx`.
    Example: merge([5, 6, 6, 7, 9, 1], (6, 7), 99) -> [5, 6, 99, 9, 1]
    """
    new_ids = []
    i = 0
    while i < len(ids):
        # is there a pair starting here, and does it match?
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(idx)     # replace the two ids with the new one
            i += 2                  # skip past both
        else:
            new_ids.append(ids[i])  # keep this id as it is
            i += 1
    return new_ids

def decode(ids):
    """Turn a list of token ids back into a string."""
    text_bytes = b"".join(vocab[idx] for idx in ids)     # look up each token's bytes, join them
    return text_bytes.decode("utf-8", errors="replace")  # bytes → string

def encode(text):
    """Turn a string into a list of token ids using the learned merges."""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        # among the pairs in this text, find the one that was merged EARLIEST in training
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break                                  # no learned merge applies any more
        ids = merge(ids, pair, merges[pair])
    return ids

# ---- train on Tiny Shakespeare ----
text = open("input.txt", encoding="utf-8").read()
tokens = list(text.encode("utf-8"))

vocab_size = 512                     # 256 bytes + 256 merges
num_merges = vocab_size - 256

ids = list(tokens)                   # copy, so we keep the original
merges = {}
for i in range(num_merges):
    stats = get_stats(ids)
    pair = max(stats, key=stats.get)
    idx = 256 + i
    ids = merge(ids, pair, idx)
    merges[pair] = idx

# ---- vocab: token id -> the bytes it stands for ----
vocab = {i: bytes([i]) for i in range(256)}
for (p0, p1), idx in merges.items():          # in the order they were learned
    vocab[idx] = vocab[p0] + vocab[p1]

print("first 20 merges:")
for (p0, p1), idx in list(merges.items())[:20]:
    print(f"  {idx}: {vocab[idx]!r}")

print("\nlast 10 merges:")
for (p0, p1), idx in list(merges.items())[-10:]:
    print(f"  {idx}: {vocab[idx]!r}")

print(f"\nbytes: {len(tokens):,}   tokens after BPE: {len(ids):,}   "
      f"compression: {len(tokens) / len(ids):.2f}x")

print("\n--- decode ---")
print(decode(ids[:40]))                     # the first 40 tokens of Shakespeare
print("round trip OK:", decode(ids) == text)
print("single byte 224:", decode([224]))

print("\n--- encode ---")
for s in ["hello world", "First Citizen:", "KING RICHARD II: Thou art banish'd.", "नमस्ते 👋"]:
    toks = encode(s)
    pieces = [vocab[t].decode("utf-8", errors="replace") for t in toks]
    ok = decode(toks) == s
    print(f"{len(s.encode('utf-8')):>3} bytes → {len(toks):>2} tokens | round trip {ok} | {pieces}")


# text = "hello नमस्ते 👋"

# print("code points:", [ord(c) for c in text])

# tokens = list(text.encode("utf-8"))
# print("bytes:      ", tokens)

# print("characters:", len(text), "  bytes:", len(tokens))



# test on the example from the table
# ids = list("aaabdaaabac".encode("utf-8"))
# print(ids)
# stats = get_stats(ids)
# print(stats)
# print("most frequent pair:", max(stats, key=stats.get))



# sample example to test the merge function
# print(merge([5, 6, 6, 7, 9, 1], (6, 7), 99))   # expect [5, 6, 99, 9, 1]

# ids = list("aaabdaaabac".encode("utf-8"))
# merges = {}
# for i in range(3):
#     stats = get_stats(ids)
#     pair = max(stats, key=stats.get)   # most frequent pair
#     idx = 256 + i                      # new token id
#     ids = merge(ids, pair, idx)
#     merges[pair] = idx                 # remember the rule
#     print(f"merge {i + 1}: {pair} -> {idx}   ids: {ids}")

# print("final length:", len(ids), "  merges:", merges)



