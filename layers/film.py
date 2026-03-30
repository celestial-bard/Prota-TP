import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
from torch import Tensor


class FiLMLayer(nn.Module):
    """
    FiLM Module
    """
    def __init__(self, embed_dim):
        super().__init__()
        self.fc_gamma = nn.Linear(embed_dim, embed_dim)
        self.fc_beta = nn.Linear(embed_dim, embed_dim)

        nn.init.constant_(self.fc_gamma.weight, 0)
        nn.init.constant_(self.fc_gamma.bias, 1.0)
        nn.init.constant_(self.fc_beta.weight, 0)
        nn.init.constant_(self.fc_beta.bias, 0)

    def forward(self, x, condition):
        """
        x: (Batch, Seq_Len, Dim)
        condition: (Batch, Dim) - z_q
        """
        gamma = self.fc_gamma(condition).unsqueeze(1) # (B, 1, D)
        beta = self.fc_beta(condition).unsqueeze(1)   # (B, 1, D)
        
        return gamma * x + beta