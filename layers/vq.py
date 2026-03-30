import torch
import torch.nn as nn


class VectorQuantizer(nn.Module):
    """
    VQ Module
    """
    def __init__(self, num_prototypes, embedding_dim, beta=0.25):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.embedding_dim = embedding_dim
        self.beta = beta  # Commitment loss weight

        # Codebook
        self.embedding = nn.Embedding(self.num_prototypes, self.embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / self.num_prototypes, 1.0 / self.num_prototypes)

    def forward(self, z):
        """
        Input: z (Batch, Dim)
        Output: z_q, loss, min_encodings
        """
        d = torch.sum(z ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1) - \
            2 * torch.matmul(z, self.embedding.weight.t())

        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1) # (B, 1)
        z_q = self.embedding(min_encoding_indices).view(z.shape) # (B, D)
        loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean((z_q - z.detach()) ** 2)
        z_q = z + (z_q - z).detach()

        return z_q, loss, min_encoding_indices