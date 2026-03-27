"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

# libraries
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ann_inp import *
# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class Lambda0Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(nlay_pinn[0], nlay_pinn[1])
        self.act1 = nn.ReLU()
        self.hidden2 = nn.Linear(nlay_pinn[1], nlay_pinn[2])
        self.act2 = nn.ReLU()
        self.hidden3 = nn.Linear(nlay_pinn[2], nlay_pinn[3])
        self.act3 = nn.ReLU()
        self.output = nn.Linear(nlay_pinn[3], nlay_pinn[-1])
  
    def forward(self, x):
        x = self.act1(self.hidden1(x))
        x = self.act2(self.hidden2(x))
        x = self.act3(self.hidden3(x))
        x = self.output(x) 
        return x

