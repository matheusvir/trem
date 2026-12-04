import torch

# Trains on CPU despite the import: manifest must win over the scan.
x = torch.zeros(4)
