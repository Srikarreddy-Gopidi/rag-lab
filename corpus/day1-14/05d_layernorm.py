import torch
import torch.nn as nn
from torch.nn import functional as F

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

block_size = 8
batch_size = 32


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y


torch.manual_seed(1337)
n_embd = 32          # size of each token's vector (C)
num_heads = 4        # how many heads run side by side
head_size = n_embd // num_heads   # 32 // 4 = 8, size of q, k, v inside each head
eval_iters = 200


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)                                   # [B, T, head_size]
        q = self.query(x)                                 # [B, T, head_size]
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5   # [B, T, T], scaled scores
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))   # hide the future
        wei = F.softmax(wei, dim=-1)                      # each row sums to 1
        v = self.value(x)                                 # [B, T, head_size]
        return wei @ v                                    # [B, T, head_size]


class MultiHeadAttention(nn.Module):
    """Several heads side by side, joined and mixed."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)   # Wo: mixes the heads

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)    # 4 x [B, T, 8] -> [B, T, 32]
        return self.proj(out)                                  # [B, T, 32]


class FeedForward(nn.Module):
    """Each token thinks on its own: 32 -> 128 -> 32."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),    # 32 -> 128
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),    # 128 -> 32
        )

    def forward(self, x):
        return self.net(x)                    # [B, T, 32] -> [B, T, 32]


class AttentionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.sa_heads = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)    # before attention
        self.ln2 = nn.LayerNorm(n_embd)    # before feed-forward
        self.ln_f = nn.LayerNorm(n_embd)   # final, before lm_head
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                       # [B, T, n_embd]
        pos_emb = self.position_embedding_table(torch.arange(T))        # [T, n_embd]
        x = tok_emb + pos_emb                                           # [B, T, n_embd]
        x = x + self.sa_heads(self.ln1(x))                              # normalise, attend, add back
        x = x + self.ffwd(self.ln2(x))                                  # normalise, feed-forward, add back
        x = self.ln_f(x)                                                # final normalise
        logits = self.lm_head(x)                                        # [B, T, vocab_size]
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]               # the model only sees block_size characters
            logits, _ = self(idx_cond)
            probs = F.softmax(logits[:, -1, :], dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model):
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


if __name__ == '__main__':
    model = AttentionLanguageModel()
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    print(logits.shape, loss.item())              # [32, 8, 65]

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for step in range(5000):
        if step % 500 == 0:
            losses = estimate_loss(model)
            print(f"step {step}: train {losses['train']:.4f}, val {losses['val']:.4f}")
        xb, yb = get_batch('train')
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    start = torch.zeros((1, 1), dtype=torch.long)
    print(decode(model.generate(start, 300)[0].tolist()))

