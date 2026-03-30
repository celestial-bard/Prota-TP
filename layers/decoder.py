import torch.nn as nn


class Decoder(nn.Module):
    def __init__(self, embed_dim=128, traj_len=50) -> None:
        super().__init__()
        
        self.embed_dim = embed_dim
        self.traj_len = traj_len

        self.out_traj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(), 
            nn.Dropout(0.1),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 2) # (delta_x, delta_y)
        )

    def forward(self, x_fuse):
        """
        x_fuse: [Batch, Seq_Len, Embed_Dim] 
        """
        # [B, L, D] -> [B, L, 2]
        out = self.out_traj(x_fuse)
        return out