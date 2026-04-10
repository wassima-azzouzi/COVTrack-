"""
Temporal Confidence Propagation (TCP) — version corrigée
Corrections :
  - Signature alignée avec l'appel dans covtrack_pp.py
  - max() Python → torch.maximum (GPU-safe + gradient OK)
  - IoU vectorisé (suppression de la triple boucle)
  - Retourne 1 valeur (final_conf), pas un tuple de 3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TemporalConfidencePropagation(nn.Module):
    """
    TCP — propagation de confiance inter-frames pour récupérer
    les détections faibles à l'aide des tracklets haute-confiance.
    Section IV-D de COVTrack++
    """

    def __init__(
        self,
        embed_dim: int   = 256,
        beta: float      = 0.3,
        tau_low: float   = 0.3,
        tau_high: float  = 0.7,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.beta      = beta
        self.tau_low   = tau_low
        self.tau_high  = tau_high

    # ── IoU vectorisé ─────────────────────────────────────────────────
    @staticmethod
    def _batch_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
        """
        boxes1 : [M, 4]
        boxes2 : [K, 4]
        → [M, K]
        """
        area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(0) * \
                (boxes1[:, 3] - boxes1[:, 1]).clamp(0)   # [M]
        area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(0) * \
                (boxes2[:, 3] - boxes2[:, 1]).clamp(0)   # [K]

        ix1 = torch.maximum(boxes1[:, 0].unsqueeze(1), boxes2[:, 0].unsqueeze(0))
        iy1 = torch.maximum(boxes1[:, 1].unsqueeze(1), boxes2[:, 1].unsqueeze(0))
        ix2 = torch.minimum(boxes1[:, 2].unsqueeze(1), boxes2[:, 2].unsqueeze(0))
        iy2 = torch.minimum(boxes1[:, 3].unsqueeze(1), boxes2[:, 3].unsqueeze(0))

        inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)   # [M, K]
        union = area1.unsqueeze(1) + area2.unsqueeze(0) - inter
        return inter / (union + 1e-8)

    # ── Forward ────────────────────────────────────────────────────────
    def forward(
        self,
        f_asso_t1:  torch.Tensor,
        f_cand_t:   torch.Tensor,
        bboxes_t1:  torch.Tensor,
        bboxes_t:   torch.Tensor,
        conf_t1:    torch.Tensor,
        conf_t:     torch.Tensor,
        labels_t1:  torch.Tensor,
        labels_t:   torch.Tensor,
    ) -> torch.Tensor:
        """
        f_asso_t1, f_cand_t : [B, M/N, D]
        bboxes_t1, bboxes_t  : [B, M/N, 4]
        conf_t1, conf_t      : [B, M/N]
        labels_t1, labels_t  : [B, M/N]
        → final_conf         : [B, N]
        """
        B          = f_asso_t1.shape[0]
        final_conf = conf_t.clone()

        for b in range(B):
            high_mask = conf_t1[b] > self.tau_high
            low_mask  = (conf_t[b] >= self.tau_low) & (conf_t[b] < self.tau_high)

            if not high_mask.any() or not low_mask.any():
                continue

            src_idx  = torch.where(high_mask)[0]   # indices sources (t-1)
            cand_idx = torch.where(low_mask)[0]     # indices candidats (t)

            f_src  = f_asso_t1[b, src_idx]          # [S, D]
            f_cand = f_cand_t [b, cand_idx]         # [K, D]

            # Similarité association
            w_asso = F.cosine_similarity(
                f_src.unsqueeze(1), f_cand.unsqueeze(0), dim=-1
            )   # [S, K]

            # IoU vectorisé
            w_iou = self._batch_iou(
                bboxes_t1[b, src_idx], bboxes_t[b, cand_idx]
            )   # [S, K]

            w = w_asso + self.beta * w_iou   # [S, K]

            # Propagation classe-conditionnelle
            lbl_src  = labels_t1[b, src_idx]    # [S]
            lbl_cand = labels_t [b, cand_idx]   # [K]

            same_class = (lbl_src.unsqueeze(1) == lbl_cand.unsqueeze(0)).float()  # [S, K]
            w_class    = w * same_class                                            # [S, K]

            w_sum = w_class.sum(dim=0)                                             # [K]
            valid = w_sum > 0

            if valid.any():
                propagated = (w_class[:, valid] * conf_t1[b, src_idx].unsqueeze(1)).sum(dim=0) \
                             / (w_sum[valid] + 1e-8)                               # [K_valid]

                # FIX: torch.maximum au lieu de max() Python
                final_conf[b, cand_idx[valid]] = torch.maximum(
                    final_conf[b, cand_idx[valid]], propagated
                )

        return final_conf   # [B, N]  — retourne 1 seule valeur
