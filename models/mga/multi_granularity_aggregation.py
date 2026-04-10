"""
Multi-Granularity Hierarchical Aggregation (MGA) — version corrigée
Corrections :
  - Une seule définition de classe (suppression du doublon)
  - Boucles Python remplacées par des opérations vectorisées GPU
  - max() Python remplacé par torch.clamp / torch.maximum
  - Gradient préservé tout au long
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class MultiGranularityHierarchicalAggregation(nn.Module):
    """
    MGA — Spatial Inclusion-Relation Mask (IoC) + TAQ-Gated Cross-Attention
    Section IV-C de COVTrack++

    Toutes les opérations sont vectorisées → GPU-friendly + gradient OK.
    """

    def __init__(
        self,
        embed_dim: int       = 256,
        ioc_threshold: float = 0.7,
        taq_threshold: float = 0.5,
        lambda_enhance: float = 0.5,
        alpha: float          = 10.0,
    ):
        super().__init__()
        self.embed_dim      = embed_dim
        self.ioc_threshold  = ioc_threshold
        self.taq_threshold  = taq_threshold
        self.lambda_enhance = lambda_enhance
        self.alpha          = alpha

        self.Wq = nn.Linear(embed_dim, embed_dim)
        self.Wk = nn.Linear(embed_dim, embed_dim)
        self.Wv = nn.Linear(embed_dim, embed_dim)

    # ── IoC vectorisé ─────────────────────────────────────────────────
    @staticmethod
    def _batch_ioc(bboxes: torch.Tensor) -> torch.Tensor:
        """
        bboxes : [B, N, 4]  normalisées [0,1]
        → M     : [B, N, N] bool  (M[b,i,j]=True si j est 'enfant' de i)
        """
        B, N, _ = bboxes.shape
        x1 = bboxes[:, :, 0]  # [B, N]
        y1 = bboxes[:, :, 1]
        x2 = bboxes[:, :, 2]
        y2 = bboxes[:, :, 3]

        area = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)   # [B, N]

        # Broadcast toutes les paires (i, j)
        ix1 = torch.maximum(x1.unsqueeze(2), x1.unsqueeze(1))     # [B, N, N]
        iy1 = torch.maximum(y1.unsqueeze(2), y1.unsqueeze(1))
        ix2 = torch.minimum(x2.unsqueeze(2), x2.unsqueeze(1))
        iy2 = torch.minimum(y2.unsqueeze(2), y2.unsqueeze(1))

        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)  # [B, N, N]

        # IoC = inter / area_j  (j est l'enfant)
        area_j = area.unsqueeze(1).expand(B, N, N)                 # [B, N, N]
        ioc    = inter / (area_j + 1e-8)

        # Masque : exclure la diagonale
        eye = torch.eye(N, dtype=torch.bool, device=bboxes.device).unsqueeze(0)
        M   = (ioc > 0.7) & ~eye
        return M, ioc

    # ── TAQ scores vectorisés ──────────────────────────────────────────
    def _taq_scores(
        self,
        f_mcue: torch.Tensor,
        prev_f_mcue: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if prev_f_mcue is None:
            return torch.ones(f_mcue.shape[0], f_mcue.shape[1], device=f_mcue.device)

        # Même principe que cycle-consistency MCF
        curr = F.normalize(f_mcue,      dim=-1)
        prev = F.normalize(prev_f_mcue, dim=-1)

        # Gestion du cas où prev a un nombre différent d'objets
        if prev.shape[1] != curr.shape[1]:
            # Interpolation simple : on prend le max de similarité
            S     = curr @ prev.transpose(-1, -2)          # [B, N, M]
            S_hat = F.softmax(self.alpha * S, dim=-1)
            taq   = S_hat.max(dim=-1).values               # [B, N]
        else:
            S      = curr @ prev.transpose(-1, -2)
            S_hat  = F.softmax(self.alpha * S, dim=-1)
            C_cycle = S_hat @ S_hat.transpose(-1, -2)
            taq    = torch.diagonal(C_cycle, dim1=-2, dim2=-1)

        return taq   # [B, N]

    # ── TAQ-Gated Cross-Attention vectorisé ──────────────────────────
    def _taq_gated_attention(
        self,
        f_mcue: torch.Tensor,
        M: torch.Tensor,
        taq: torch.Tensor,
    ) -> torch.Tensor:
        """
        Vectorisé : remplace la double boucle for b / for i par du batch matmul.
        """
        B, N, D = f_mcue.shape
        Q = self.Wq(f_mcue)   # [B, N, D]
        K = self.Wk(f_mcue)   # [B, N, D]
        V = self.Wv(f_mcue)   # [B, N, D]

        # Gate TAQ : [B, N] → [B, N, N] (gate sur les enfants j)
        gate = (taq > self.taq_threshold).float()          # [B, N]
        gate_matrix = gate.unsqueeze(1).expand(B, N, N)    # [B, N, N]

        # Attention scores [B, N, N]
        scale = D ** 0.5
        attn  = (Q @ K.transpose(-1, -2)) / scale          # [B, N, N]

        # Masque : seuls les enfants (M) avec gate actif contribuent
        mask = M.float() * gate_matrix                     # [B, N, N]

        # Annuler les positions hors masque avec -inf avant softmax
        attn_masked = attn.masked_fill(mask == 0, float("-inf"))

        # Lignes entièrement masquées (aucun enfant) → distribution nulle
        all_inf = (mask == 0).all(dim=-1, keepdim=True)    # [B, N, 1]
        attn_masked = attn_masked.masked_fill(all_inf.expand_as(attn_masked), 0.0)
        has_children = ~all_inf.squeeze(-1)                # [B, N]

        attn_weights = torch.zeros_like(attn)
        if has_children.any():
            attn_weights[has_children] = F.softmax(
                attn_masked[has_children], dim=-1
            )

        aggregated = attn_weights @ V   # [B, N, D]
        return aggregated

    # ── Forward ────────────────────────────────────────────────────────
    def forward(
        self,
        f_mcue: torch.Tensor,
        bboxes: torch.Tensor,
        prev_f_mcue: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        f_mcue     : [B, N, D]
        bboxes     : [B, N, 4] normalisées
        prev_f_mcue: [B, M, D] ou None
        → (f_mgra [B, N, D], taq [B, N])
        """
        B, N, D = f_mcue.shape

        # 1. Masque IoC
        M, _ = self._batch_ioc(bboxes)

        # 2. Scores TAQ
        taq = self._taq_scores(f_mcue, prev_f_mcue)

        # 3. TAQ-Gated Cross-Attention (vectorisé)
        aggregated = self._taq_gated_attention(f_mcue, M, taq)

        # 4. Résidu
        f_mgra = f_mcue + self.lambda_enhance * aggregated

        return f_mgra, taq
