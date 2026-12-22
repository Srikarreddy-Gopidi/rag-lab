import torch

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
batch_size = 4


def get_batch(split):
    d = train_data if split == 'train' else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y


# ---------- Stage 2: bigram language model ----------
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(1337)


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # row i holds the scores (logits) for the character that follows character i
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.token_embedding_table(idx)          # [B, T, C]
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temp=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]                      # last position only: [B, C]
            logits = logits / temp
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # [B, 1]
            idx = torch.cat((idx, idx_next), dim=1)       # [B, T+1]
        return idx


if __name__ == '__main__':
    model = BigramLanguageModel(vocab_size)
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    print(logits.shape, loss.item())          # expect [4, 8, vocab_size] and about 4.2

    start = torch.zeros((1, 1), dtype=torch.long)
    print(decode(model.generate(start, 100)[0].tolist()))   # gibberish before training

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batch_size = 32
    for step in range(3000):
        xb, yb = get_batch('train')
        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print(step, loss.item())
    print(loss.item())                        # roughly 2.5 after training
    print(decode(model.generate(start, 300)[0].tolist()))
