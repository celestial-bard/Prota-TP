import torch.nn as nn
from neural.nn.pos_encoding import PositionalEncoding


class Encoder(nn.Module):
    def __init__(
        self, 
        embed_dim=128, 
        traj_len=50, 
        num_heads=8, 
        ff_hidden_size=512, 
        depths=2, 
        dropout=0.1
    ):
        super().__init__()

        self.input_embed = nn.Sequential(
            nn.Linear(2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim)
        )

        self.pos_encoder = PositionalEncoding(embed_dim, max_len=traj_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_hidden_size,
            dropout=dropout,
            activation='gelu',
            batch_first=True, # [Batch, Seq, Dim]
            norm_first=True   # Pre-Norm
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depths)

    def forward(self, x_src):
        """
        x_src: [Batch, Seq_Len, 2]
        """
        # [B, L, 2] -> [B, L, D]
        x = self.input_embed(x_src)
        x = self.pos_encoder(x)
        
        # output: [B, L, D]
        x_enc = self.transformer_encoder(x)

        return x_enc