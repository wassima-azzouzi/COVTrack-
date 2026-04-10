"""
Association Loss — version unifiée et canonique
Correction : une seule implémentation, suppression du print() module-level
"""

import torch
import torch.nn.functional as F
from typing import List, Optional


def association_loss(
    feat_t:        torch.Tensor,
    feat_tp1:      torch.Tensor,
    device:        torch.device,
    temperature:   float = 0.07,
    inst_ids_t:    Optional[List] = None,
    inst_ids_tp1:  Optional[List] = None,
) -> torch.Tensor:
    """
    Loss d'association inter-frames L_m-cue.

    Mode 1 — avec IDs d'instances (supervisé) :
        inst_ids_t et inst_ids_tp1 fournis → cross-entropy ciblée

    Mode 2 — sans IDs (auto-supervisé / contrastif symétrique) :
        cross-entropy symétrique sur la diagonale (identité)

    Args:
        feat_t, feat_tp1 : [1, N, D] ou [B, N, D]
        temperature      : scaling de la matrice de similarité
    Returns:
        loss scalaire différentiable
    """
    f_t   = F.normalize(feat_t.squeeze(0),   dim=-1)   # [N_t,   D]
    f_tp1 = F.normalize(feat_tp1.squeeze(0), dim=-1)   # [N_tp1, D]

    if f_t.shape[0] == 0 or f_tp1.shape[0] == 0:
        return torch.tensor(0.0, device=device, requires_grad=True)

    S = torch.mm(f_t, f_tp1.T)   # [N_t, N_tp1]

    # Mode supervisé
    if inst_ids_t is not None and inst_ids_tp1 is not None:
        id2j    = {iid: j for j, iid in enumerate(inst_ids_tp1)}
        targets, valid_rows = [], []
        for i, iid in enumerate(inst_ids_t):
            if iid in id2j:
                targets.append(id2j[iid])
                valid_rows.append(i)

        if len(valid_rows) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        S_valid  = S[valid_rows]
        targets_t = torch.tensor(targets, dtype=torch.long, device=device)
        return F.cross_entropy(S_valid / temperature, targets_t)

    # Mode auto-supervisé (symétrique)
    n      = min(S.shape[0], S.shape[1])
    S      = S[:n, :n]
    labels = torch.arange(n, device=device)
    loss1  = F.cross_entropy(S   / temperature, labels)
    loss2  = F.cross_entropy(S.T / temperature, labels)
    return (loss1 + loss2) / 2.0
