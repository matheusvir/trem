import torch
from torch import nn

model = nn.Linear(10, 2)
model.to("cuda")
