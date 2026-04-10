"""
COVTrack++ — Modèle principal (version corrigée)
Corrections :
  - Signature TCP alignée avec l'implémentation réelle
  - Dépacking TCP corrigé (retourne 1 valeur, pas 3)
  - Appel MGA corrigé (passe bboxes)
  - Semantic reshapé [P,D] → [B,N,D] avant MCF
"""

import torch
import torch.nn as nn
from typing import Optional, Dict

from models.feature_extraction.feature_extraction import FeatureExtractionModule
from models.mcf.multi_cue_adaptive_fusion import MultiCueAdaptiveFusion
from models.mga.multi_granularity_aggregation import MultiGranularityHierarchicalAggregation
from models.tcp.temporal_confidence_propagation import TemporalConfidencePropagation


class COVTrackPP(nn.Module):
    """
    COVTrack++ — Synergistic Paradigm : MCF + MGA + TCP
    """
    def __init__(self, embed_dim: int = 256, num_classes: int = 3):
        super().__init__()
        self.embed_dim  = embed_dim
        self.num_classes = num_classes

        self.feature_extractor = FeatureExtractionModule(embed_dim=embed_dim)
        self.mcf = MultiCueAdaptiveFusion(embed_dim=embed_dim)
        self.mga = MultiGranularityHierarchicalAggregation(embed_dim=embed_dim)
        self.tcp = TemporalConfidencePropagation(embed_dim=embed_dim)

    def forward(
        self,
        images: torch.Tensor,
        bboxes: Optional[torch.Tensor] = None,
        text_prompts: Optional[list]   = None,
        prev_data: Optional[Dict]      = None,
    ) -> Dict:
        """
        Args:
            images       : [B, 3, H, W]
            bboxes       : [B, N, 4]  coordonnées normalisées [0,1]
            text_prompts : List[str] longueur N
            prev_data    : sorties du frame précédent
        """
        B      = images.shape[0]
        device = images.device

        # 1. Feature Extraction
        features   = self.feature_extractor(images, bboxes, text_prompts)
        appearance = features["appearance"]   # [B, N, D]
        location   = features["location"]     # [B, N, D]
        N          = appearance.shape[1]
        D          = self.embed_dim

        # FIX: semantic [P, D] → [B, N, D]
        semantic_raw = features["semantic"]
        if semantic_raw is not None:
            P = semantic_raw.shape[0]
            idx      = torch.arange(N, device=device) % P
            semantic = semantic_raw[idx].unsqueeze(0).expand(B, N, D).contiguous()
        else:
            semantic = torch.zeros(B, N, D, device=device)

        prev_app = prev_data.get("appearance") if prev_data else None
        prev_loc = prev_data.get("location")   if prev_data else None
        prev_sem = prev_data.get("semantic")   if prev_data else None

        # 2. MCF
        fused_mcf, confs_mcf = self.mcf(
            appearance=appearance,
            location=location,
            semantic=semantic,
            prev_appearance=prev_app,
            prev_location=prev_loc,
            prev_semantic=prev_sem,
        )

        # 3. MGA — FIX: passe bboxes (requis par la vraie signature)
        prev_fmcue = prev_data.get("final_feat") if prev_data else None
        _bboxes    = bboxes if bboxes is not None else torch.zeros(B, N, 4, device=device)
        fused_mga, _ = self.mga(fused_mcf, _bboxes, prev_fmcue)

        # 4. TCP — FIX: signature alignée, retour simple (1 valeur)
        curr_conf = confs_mcf["intra_loc"].squeeze(-1)  # [B, N]
        if prev_data and "conf" in prev_data and "boxes" in prev_data:
            M = prev_data["conf"].shape[1]
            final_conf = self.tcp(
                f_asso_t1=prev_data["final_feat"],
                f_cand_t =fused_mga,
                bboxes_t1=prev_data["boxes"],
                bboxes_t =_bboxes,
                conf_t1  =prev_data["conf"],
                conf_t   =curr_conf,
                labels_t1=prev_data.get("labels", torch.zeros(B, M, dtype=torch.long, device=device)),
                labels_t =torch.zeros(B, N, dtype=torch.long, device=device),
            )
        else:
            final_conf = curr_conf

        return {
            "final_feat": fused_mga,
            "confidence": final_conf,
            "features"  : features,
            "confs_mcf" : confs_mcf,
            "semantic"  : semantic,
        }
