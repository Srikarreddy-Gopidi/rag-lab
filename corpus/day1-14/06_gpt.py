import torch
import torch.nn as nn
from torch.nn import functional as F

# ---------------- settings ----------------
# SMALL: runs on a laptop in a few minutes.  BIG: needs a GPU (Colab).
PRESET = 'big'  # 'small' or 'big'
if PRESET == 'small':
    batch_size, block_size = 32, 32
    n_embd, n_head, n_layer = 64, 4, 4
    dropout, learning_rate, max_iters = 0.1, 1e-3, 5000
else:
    batch_size, block_size = 64, 256
    n_embd, n_head, n_layer = 384, 6, 6
    dropout, learning_rate, max_iters = 0.2, 3e-4, 5000
eval_interval, eval_iters = 500, 200
head_size = n_embd // n_head

device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(1337)

# ---------------- data ----------------
text = open('input.txt', encoding='utf-8').read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: ''.join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------------- model ----------------
class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                        # [B, T, head_size]
        q = self.query(x)                                      # [B, T, head_size]
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5    # [B, T, T]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)                                # drop some attention weights
        v = self.value(x)                                      # [B, T, head_size]
        return wei @ v                                         # [B, T, head_size]


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)   # Wo
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)    # [B, T, n_embd]
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: communicate (attention), then compute (feed-forward)."""

    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward()

    def forward(self, x):
        x = x + self.sa(self.ln1(x))       # normalise, attend, add back
        x = x + self.ffwd(self.ln2(x))     # normalise, feed-forward, add back
        return x                           # [B, T, n_embd]


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])   # each has its OWN weights
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                       # [B, T, n_embd]
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))   # [T, n_embd]
        x = tok_emb + pos_emb                                           # [B, T, n_embd]
        x = self.blocks(x)                                              # [B, T, n_embd]
        x = self.ln_f(x)                                                # [B, T, n_embd]
        logits = self.lm_head(x)                                        # [B, T, vocab_size]
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temp, top_k=None, top_p=None):
        print(temp, top_k, top_p)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temp                         # scale by temperature
            if top_k is not None:                                    # 2. top-k
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            if top_p is not None:                                    # 3. top-p
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = (cum_probs - sorted_probs) > top_p          # mass BEFORE this token already ≥ p
                sorted_logits[remove] = float('-inf')
                logits = torch.full_like(logits, float('-inf')).scatter(-1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model):
    model.eval()                      # turns dropout off
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()                     # turns dropout back on
    return out


if __name__ == '__main__':
    model = GPT().to(device)
    print(f'device: {device}, parameters: {sum(p.numel() for p in model.parameters()):,}')
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    print(logits.shape, loss.item())

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    for step in range(max_iters):
        if step % eval_interval == 0:
            losses = estimate_loss(model)
            print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f}")
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(model.generate(start, 500, temp=1.0)[0].tolist()))
