import importlib.util
import sys
import torch
import argparse
p = argparse.ArgumentParser()
p.add_argument('--n', type=int, default=500)
p.add_argument('--temp', type=float, default=1.0)
p.add_argument('--top_k', type=int, default=None)
p.add_argument('--top_p', type=float, default=None)
args = p.parse_args()

# usage: python day1-14/generate.py [number_of_characters]
# Loads the weights saved by 06_gpt.py (same PRESET) and prints new text, no retraining.
spec = importlib.util.spec_from_file_location('gpt', 'day1-14/06_gpt.py')
gpt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpt)

#n_chars = int(sys.argv[1]) if len(sys.argv) > 1 else 500
model = gpt.GPT().to(gpt.device)
model.load_state_dict(torch.load(f'gpt_{gpt.PRESET}.pt', map_location=gpt.device))
model.eval()
start = torch.zeros((1, 1), dtype=torch.long, device=gpt.device)
print(gpt.decode(model.generate(start, args.n, temp=args.temp, top_k=args.top_k, top_p=args.top_p)[0].tolist()))
