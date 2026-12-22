import torch
from torch.nn import functional as F

torch.manual_seed(1337)

# tiny example from the notes: three positions, one number each
x_small = torch.tensor([[2.0], [4.0], [6.0]])         # [T=3, C=1]
tril3 = torch.tril(torch.ones(3, 3))
w3 = tril3 / tril3.sum(1, keepdim=True)
print(w3)
print(w3 @ x_small)                                    # [2, 3, 4]

# a batch of 4 sequences, 8 positions, 2 numbers per position
B, T, C = 4, 8, 2
x = torch.randn(B, T, C)

# version 1: loops (slow, easy to read)
xbow = torch.zeros(B, T, C)
for b in range(B):
    for t in range(T):
        xbow[b, t] = x[b, :t + 1].mean(0)

# version 2: one matrix multiply with a normalised triangle
wei = torch.tril(torch.ones(T, T))
wei = wei / wei.sum(1, keepdim=True)                  # [T, T]
xbow2 = wei @ x                                        # [T, T] @ [B, T, C] -> [B, T, C]

# version 3: mask with -inf, then softmax (the form attention will use)
tril = torch.tril(torch.ones(T, T))
wei = torch.zeros(T, T)
wei = wei.masked_fill(tril == 0, float('-inf'))
wei = F.softmax(wei, dim=-1)
xbow3 = wei @ x

print(torch.allclose(xbow, xbow2, atol=1e-6), torch.allclose(xbow, xbow3, atol=1e-6))   # True True
print(wei[:3, :3])