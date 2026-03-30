import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor


class ProtoAttackLoss(nn.Module):
    def __init__(self, lambda_adv=1.0, lambda_smooth=0.5, lambda_vq=1.0, lambda_nce=0.1, temperature=0.07):
        super().__init__()
        self.lambda_adv = lambda_adv
        self.lambda_smooth = lambda_smooth
        self.lambda_vq = lambda_vq
        self.lambda_nce = lambda_nce
        self.temperature = temperature
        
        self.nce_criterion = nn.CrossEntropyLoss()

    def forward(
        self, 
        delta: Tensor,            
        pred_traj: Tensor,        
        gt_traj: Tensor,          
        vq_loss: Tensor,          
        h_global: Tensor,         
        z_q: Tensor,              
        prototypes: Tensor,      
        prototype_indices: Tensor 
    ):

        ade = torch.mean(torch.norm(pred_traj - gt_traj, dim=-1))
        l_adv = -torch.log(ade + 1e-6)

        diff1 = delta[:, 1:, :] - delta[:, :-1, :]
        diff2 = diff1[:, 1:, :] - diff1[:, :-1, :]
        l_smooth = torch.mean(torch.norm(diff2, dim=-1))

        l_vq = vq_loss

        h_norm = F.normalize(h_global, dim=1)      # (B, D)
        proto_norm = F.normalize(prototypes, dim=1)# (K, D)

        logits = torch.matmul(h_norm, proto_norm.t()) / self.temperature
        
        # with torch.no_grad():
        #      pass
        # z_q_norm = F.normalize(z_q, dim=1)
        # pos_sim = torch.sum(h_norm * z_q_norm, dim=1, keepdim=True) / self.temperature
        # all_sim = torch.matmul(h_norm, proto_norm.t()) / self.temperature
        # target_idx = torch.argmax(all_sim, dim=1) 
        target = prototype_indices.view(-1)
        
        # l_nce = self.nce_criterion(all_sim, target_idx)
        l_nce = self.nce_criterion(logits, target)

        loss_total = (self.lambda_adv * l_adv) + \
                     (self.lambda_smooth * l_smooth) + \
                     (self.lambda_vq * l_vq) + \
                     (self.lambda_nce * l_nce)
                     
        return loss_total, {
            "l_adv": l_adv.item(),
            "l_smooth": l_smooth.item(),
            "l_vq": l_vq.item(),
            "l_nce": l_nce.item()
        }