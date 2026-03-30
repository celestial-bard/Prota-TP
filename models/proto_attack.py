import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Dict
from torch import Tensor

from layers.encoder import Encoder
from layers.decoder import Decoder
from layers.vq import VectorQuantizer
from layers.film import FiLMLayer


class ProtoAttack(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        enc_depth=1,
        num_heads=8,
        drop_path=0.2,
        traj_len=50,
        num_prototypes=16, # Proto nums
        vq_beta=0.25       # VQ Loss weight
    ) -> None:
        super().__init__()
        
        # Encoder
        self.encoder = Encoder(embed_dim, traj_len, num_heads, embed_dim * 4, enc_depth, drop_path)
        
        # VQ 
        self.vq_layer = VectorQuantizer(num_prototypes, embed_dim, vq_beta)
        
        # FM
        self.film_layer = FiLMLayer(embed_dim)
        
        # Decoder
        self.decoder = Decoder(embed_dim, traj_len)

        # Normalize
        self.pre_film_norm = nn.LayerNorm(embed_dim)

    def forward(self, data: Dict[str, Tensor]):
        x_src = data['x_src'] # (B, L, 2)
        x_enc = self.encoder(x_src) 
        if isinstance(x_enc, tuple): 
            x_enc = x_enc[0]

        h_global = torch.mean(x_enc, dim=1) # (B, D)
        z_q, vq_loss, encoding_indices = self.vq_layer(h_global)

        x_norm = self.pre_film_norm(x_enc)
        x_modulated = self.film_layer(x_norm, z_q)

        out = self.decoder(x_modulated)
        
        b, l, d = x_enc.shape
        out = out.view(b, l, 2) 

        return {
            'y_hat': out,           
            'vq_loss': vq_loss,     
            'h_global': h_global,   
            'z_q': z_q,             
            'prototypes': self.vq_layer.embedding.weight, 
            'encoding_indices': encoding_indices   
        }
