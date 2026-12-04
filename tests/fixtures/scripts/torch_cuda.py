import torch
import torch.nn as nn

model = nn.Linear(10, 2)
model.to("cuda")
