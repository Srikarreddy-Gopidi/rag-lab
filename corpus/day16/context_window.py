"""
Context window experiments (Day 16).

Run from the project root:
    python day16/context_window.py

Experiments:
    1. Hit the hard limit: feed the GPT exactly block_size tokens, then one more.
    2. KV cache vs attention cost as the window grows.

Uses the GPT class from day1-14/06_gpt.py with random weights (shapes are all
that matter here), so no training runs and gpt_<preset>.pt isn't loaded.
"""

import importlib.util
import torch

GPT_PATH = "day1-14/06_gpt.py"
BYTES_PER_NUMBER = 4                      # float32
WINDOW_SIZES = [256, 512, 1024, 2048]


# ---------------------------------------------------------------- helpers
def load_gpt_module(path=GPT_PATH):
    """Import the GPT code (the blueprint) without running its training loop."""
    spec = importlib.util.spec_from_file_location("gpt", path)
    gpt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpt)
    return gpt


def build_model(gpt, device):
    """A fresh GPT with random weights on the given device, in eval mode."""
    model = gpt.GPT().to(device)
    model.eval()
    return model


def run(model, T, device):
    """Forward pass on a dummy sequence of T tokens; returns the logits shape."""
    idx = torch.zeros((1, T), dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _ = model(idx)
    return tuple(logits.shape)


# ---------------------------------------------------------------- experiments
def experiment1_hard_limit(gpt):
    print("=== 1. the hard limit ===")
    B = gpt.block_size
    print("block_size (context window):", B)

    # a) exactly B tokens: fits the window
    model = build_model(gpt, gpt.device)
    print(f"T = {B}   → works, logits shape {run(model, B, gpt.device)}")

    # b) one token too many, on the CPU, where lookups are checked
    #    (on MPS the out-of-range lookup can go unchecked and fail later at the tril mask)
    model_cpu = build_model(gpt, "cpu")
    try:
        run(model_cpu, B + 1, "cpu")
    except Exception as e:
        print(f"T = {B + 1}   → {type(e).__name__}: {e}")

    # c) the fix generate() uses: keep only the last B tokens
    idx_long = torch.zeros((1, B + 1), dtype=torch.long)
    cropped = idx_long[:, -B:].to(gpt.device)
    with torch.no_grad():
        logits, _ = model(cropped)
    print(f"after crop T = {cropped.shape[1]} → works again, logits shape {tuple(logits.shape)}")
    return model


def experiment2_kv_vs_attention(gpt, model):
    print("\n=== 2. KV cache vs attention, as the window grows ===")
    n_layer, n_head, n_embd = gpt.n_layer, gpt.n_head, gpt.n_embd

    weights_mb = sum(p.numel() for p in model.parameters()) * BYTES_PER_NUMBER / 1e6
    print(f"model weights: {weights_mb:.1f} MB")

    print(f"{'T':>6} | {'KV cache (MB)':>13} | {'attention scores per layer':>27}")
    for T in WINDOW_SIZES:
        kv_mb = 2 * n_layer * T * n_embd * BYTES_PER_NUMBER / 1e6   # K and V, every layer, every token: linear in T
        scores = n_head * T * T                                       # a T × T grid per head: quadratic in T
        print(f"{T:>6} | {kv_mb:>13.1f} | {scores:>27,}")


# ---------------------------------------------------------------- main
def main():
    gpt = load_gpt_module()
    model = experiment1_hard_limit(gpt)
    experiment2_kv_vs_attention(gpt, model)


if __name__ == "__main__":
    main()