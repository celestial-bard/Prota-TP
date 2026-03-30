import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

from utils.optimizer import WarmupCosLR
from models.proto_attack import ProtoAttack
from losses.p_at_loss import ProtoAttackLoss

from exp_methods.forecast_mae_api import ForecastMAE 
# from metrics.metric_utils import sort_predictions

from models.proto_attack import ProtoAttack

def sort_predictions(predictions, probability, k=6):
    """Sort the predictions based on the probability of each mode.
    Args:
        predictions (torch.Tensor): The predicted trajectories [b, k, t, 2].
        probability (torch.Tensor): The probability of each mode [b, k].
    Returns:
        torch.Tensor: The sorted predictions [b, k', t, 2].
    """
    indices = torch.argsort(probability, dim=-1, descending=True)
    sorted_prob = probability[torch.arange(probability.size(0))[:, None], indices]
    sorted_predictions = predictions[
        torch.arange(predictions.size(0))[:, None], indices
    ]
    return sorted_predictions[:, :k], sorted_prob[:, :k]


class Trainer(pl.LightningModule):
    def __init__(
        self,
        dim=128,
        encoder_depth=2, 
        num_heads=8,
        traj_len=50,
        drop_path=0.2,
        num_prototypes=16, 

        lambda_adv=1.0,
        lambda_smooth=0.5,
        lambda_vq=1.0,
        lambda_nce=0.1,
        
        disc_ckpt_pth: str = None,
        pretrained_weights: str = None,
        lr: float = 1e-4, 
        warmup_epochs: int = 5,
        epochs: int = 60,
        weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.gen_net = ProtoAttack(
            embed_dim=dim,
            enc_depth=encoder_depth,
            num_heads=num_heads,
            drop_path=drop_path,
            traj_len=traj_len,
            num_prototypes=num_prototypes
        )

        self.criterion = ProtoAttackLoss(
            lambda_adv=lambda_adv,
            lambda_smooth=lambda_smooth,
            lambda_vq=lambda_vq,
            lambda_nce=lambda_nce
        )

        self.victim_net = ForecastMAE()
        if disc_ckpt_pth:
            self.init_victim_net(disc_ckpt_pth)

        self.victim_net.eval()
        for param in self.victim_net.parameters():
            param.requires_grad = False

        if pretrained_weights is not None:
            self.load_from_checkpoint(pretrained_weights)

    def init_victim_net(self, ckpt_pth: str):
        ckpt = torch.load(ckpt_pth, map_location=self.device)
        if "state_dict" in ckpt:
            self.victim_net.load_state_dict(ckpt["state_dict"], strict=False)
        else:
            self.victim_net.load_state_dict(ckpt, strict=False)
        print(f'Frozen Victim Model loaded from {ckpt_pth}')

    def forward(self, data):
        x_pos_orig = data['x_positions'][:, 0, ...].clone() # (B, 50, 2)

        gen_out = self.gen_net({
            'x_src': x_pos_orig # (B, 50, 2)
        })
        
        perturbation = gen_out['y_hat'] # (B, 50, 2) delta
        x_perturbed = x_pos_orig + perturbation

        data_adv = data.copy() 
        x_diff_adv = x_perturbed[..., 1:50, :] - x_perturbed[..., :49, :]

        x_base = data['x'].clone()
        x_base[:, 0, 1:50] = x_diff_adv
        x_base[:, 0, 0, :] = torch.zeros(2).to(x_base.device)
        data_adv['x'] = x_base

        x_pos_base = data['x_positions'].clone()
        x_pos_base[:, 0, ...] = x_perturbed 
        data_adv['x_positions'] = x_pos_base

        with torch.no_grad():
            clean_out = self.victim_net(data)

        adv_out = self.victim_net(data_adv)

        return {
            'delta': perturbation,
            'adv_pred_traj': adv_out['y_hat'], # (B, K, L_pred, 2)
            'gt_traj': data['y'][:, 0, ...],
            
            'vq_loss': gen_out['vq_loss'],
            'h_global': gen_out['h_global'],
            'z_q': gen_out['z_q'],
            'prototypes': gen_out['prototypes'],
            'encoding_indices': gen_out['encoding_indices'],

            'clean_pred_traj': clean_out['y_hat'],
            'clean_pi': clean_out['pi'],
            'adv_pi': adv_out['pi']
        }

    def training_step(self, data, batch_idx):
        out_dict = self(data)

        adv_pred = out_dict['adv_pred_traj'] # (B, 6, 30, 2)
        pi = out_dict['adv_pi']              # (B, 6)

        sorted_traj, _ = sort_predictions(adv_pred, pi)
        best_mode_pred = sorted_traj[:, 0, ...] # (B, 30, 2)

        total_loss, loss_dict = self.criterion(
            delta=out_dict['delta'],
            pred_traj=best_mode_pred, 
            gt_traj=out_dict['gt_traj'],
            vq_loss=out_dict['vq_loss'],
            h_global=out_dict['h_global'],
            z_q=out_dict['z_q'],
            prototypes=out_dict['prototypes'],
            prototype_indices=out_dict['encoding_indices']
        )

        for k, v in loss_dict.items():
            self.log(f"train/{k}", v, on_step=True, on_epoch=True, prog_bar=False, sync_dist=True)
        
        self.log("train/loss", total_loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)

        return total_loss

    def validation_step(self, data, batch_idx):
        out_dict = self(data)
        
        adv_pred = out_dict['adv_pred_traj']
        pi = out_dict['adv_pi']
        sorted_traj, _ = sort_predictions(adv_pred, pi)
        best_mode_pred = sorted_traj[:, 0, ...]

        total_loss, loss_dict = self.criterion(
            delta=out_dict['delta'],
            pred_traj=best_mode_pred, 
            gt_traj=out_dict['gt_traj'],
            vq_loss=out_dict['vq_loss'],
            h_global=out_dict['h_global'],
            z_q=out_dict['z_q'],
            prototypes=out_dict['prototypes'],
            prototype_indices=out_dict['encoding_indices']
        )

        clean_pred = out_dict['clean_pred_traj']
        clean_pi = out_dict['clean_pi']
        sorted_clean, _ = sort_predictions(clean_pred, clean_pi)
        clean_ade = F.l1_loss(sorted_clean[:, 0, ...], out_dict['gt_traj'])
        adv_ade = F.l1_loss(best_mode_pred, out_dict['gt_traj'])
        
        ade_increase = adv_ade - clean_ade

        self.log("val/total_loss", total_loss, on_epoch=True, sync_dist=True)
        self.log("val/adv_loss", loss_dict['l_adv'], on_epoch=True, sync_dist=True)
        self.log("val/ade_increase", ade_increase, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        whitelist_weight_modules = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.MultiheadAttention, nn.TransformerEncoderLayer)
        blacklist_weight_modules = (nn.LayerNorm, nn.Embedding, nn.BatchNorm1d)

        param_dict = {pn: p for pn, p in self.gen_net.named_parameters() if p.requires_grad}
        
        decay = set()
        no_decay = set()

        for mn, m in self.gen_net.named_modules():
            for pn, p in m.named_parameters(recurse=False):
                if not p.requires_grad:
                    continue

                full_pn = f"{mn}.{pn}" if mn else pn
                
                if pn.endswith('bias'):
                    no_decay.add(full_pn)
                elif pn.endswith('weight'):
                    if isinstance(m, whitelist_weight_modules):
                        decay.add(full_pn)
                    elif isinstance(m, blacklist_weight_modules):
                        no_decay.add(full_pn)
                    else:
                        no_decay.add(full_pn)
                else:
                    no_decay.add(full_pn)

        inter = decay & no_decay
        if inter:
            decay = decay - inter

        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))], 
                "weight_decay": self.hparams.weight_decay
            },
            {
                "params": [param_dict[pn] for pn in sorted(list(no_decay))], 
                "weight_decay": 0.0
            },
        ]

        optimizer = torch.optim.AdamW(
            optim_groups, 
            lr=self.hparams.lr, 
            weight_decay=0.0
        )
        
        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self.hparams.lr,
            min_lr=1e-6,
            warmup_epochs=self.hparams.warmup_epochs,
            epochs=self.hparams.epochs,
        )
        
        return [optimizer], [scheduler]