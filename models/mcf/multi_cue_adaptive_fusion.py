"""
Multi-Cue Adaptive Fusion (MCF) — version corrigée
Correction : suppression des print() module-level
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class SelfAttentiveGatedNetwork(nn.Module):
    """SGN — produit les confidences intra-frame c_loc et c_sem"""

    def __init__(self, embed_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.proj = nn.Linear(3 * embed_dim, hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True, dropout=0.1)
        self.gate = nn.Linear(hidden_dim, 2)

    def forward(self, concat_cues: torch.Tensor) -> torch.Tensor:
        B, N, _ = concat_cues.shape
        x = self.proj(concat_cues)           # [B, N, hidden_dim]
        x = x.view(B * N, 1, -1)
        attn_out, _ = self.attn(x, x, x)
        x = attn_out.squeeze(1)              # [B*N, hidden_dim]
        gates = torch.sigmoid(self.gate(x))  # [B*N, 2]
        return gates.view(B, N, 2)


class MultiCueAdaptiveFusion(nn.Module):
    """
    MCF — Dual-perspective confidence + MFN + refinement
    (Section IV-B de COVTrack++)
    """

    def __init__(self, embed_dim: int = 256, alpha: float = 10.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.alpha     = alpha
        self.sgn       = SelfAttentiveGatedNetwork(embed_dim)
        self.mfn       = nn.Sequential(
            nn.Linear(3 * embed_dim, 2 * embed_dim),
            nn.ReLU(),
            nn.Linear(2 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def _cycle_consistency(self, curr: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """Équation (2) : cycle-consistency score [B, N, 1]"""
        S      = torch.matmul(curr, prev.transpose(-1, -2))           # [B, N, M]
        S_hat  = F.softmax(self.alpha * S, dim=-1)
        C_cycle = torch.matmul(S_hat, S_hat.transpose(-1, -2))        # [B, N, N]
        c_inter = torch.diagonal(C_cycle, dim1=-2, dim2=-1)           # [B, N]
        return c_inter.unsqueeze(-1)                                   # [B, N, 1]

    def forward(
        self,
        appearance: torch.Tensor,
        location: torch.Tensor,
        semantic: torch.Tensor,
        prev_appearance: Optional[torch.Tensor] = None,
        prev_location:   Optional[torch.Tensor] = None,
        prev_semantic:   Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict]:
        B, N, D = appearance.shape
        device  = appearance.device

        # 1. Intra-frame confidence (SGN)
        concat      = torch.cat([appearance, location, semantic], dim=-1)
        intra_gates = self.sgn(concat)                   # [B, N, 2]
        c_intra_loc = intra_gates[..., 0:1]
        c_intra_sem = intra_gates[..., 1:2]

        # 2. Inter-frame confidence (Cycle Consistency)
        ones = torch.ones(B, N, 1, device=device)
        if prev_appearance is not None and prev_location is not None and prev_semantic is not None:
            c_inter_app = self._cycle_consistency(appearance, prev_appearance)
            c_inter_loc = self._cycle_consistency(location,   prev_location)
            c_inter_sem = self._cycle_consistency(semantic,   prev_semantic)
        else:
            c_inter_app = c_inter_loc = c_inter_sem = ones

        # 3. Pondération (Eq. 3)
        loc_weighted = c_intra_loc * c_inter_loc * location
        sem_weighted = c_intra_sem * c_inter_sem * semantic

        # 4. MFN Fusion (Eq. 4)
        combined   = torch.cat([appearance, loc_weighted, sem_weighted], dim=-1)
        fused_base = self.mfn(combined)

        # 5. Refinement final (Eq. 5)
        final_feat = c_inter_app * appearance + (1 - c_inter_app) * fused_base

        confidences = {
            "intra_loc": c_intra_loc,
            "intra_sem": c_intra_sem,
            "inter_app": c_inter_app,
            "inter_loc": c_inter_loc,
            "inter_sem": c_inter_sem,
        }
        return final_feat, confidences
