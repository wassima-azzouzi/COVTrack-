"""
Feature Extraction — version corrigée
Corrections :
  - Convention bboxes unifiée : toujours normalisées [0,1]
  - backbone.no_grad() rendu optionnel via freeze_backbone
  - clip chargé une seule fois (partageable)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from typing import List, Optional


class FeatureExtractionModule(nn.Module):
    """
    - Appearance : ResNet50 + crop/pool par bbox normalisée
    - Semantic   : CLIP text encoder (open-vocabulary)
    - Location   : MLP sur bbox normalisée [x1,y1,x2,y2]
    """

    def __init__(
        self,
        embed_dim: int = 256,
        clip_model_name: str = "ViT-B/32",
        freeze_backbone: bool = True,
        shared_clip=None,          # passer un modèle CLIP déjà chargé
    ):
        super().__init__()
        self.embed_dim      = embed_dim
        self.freeze_backbone = freeze_backbone

        # Backbone Appearance (ResNet50 sans FC + GlobalAvgPool)
        resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        self.backbone      = nn.Sequential(*list(resnet.children())[:-2])
        self.backbone_pool = nn.AdaptiveAvgPool2d(1)
        self.appearance_proj = nn.Sequential(
            nn.Linear(2048, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # CLIP (partagé si fourni)
        if shared_clip is not None:
            self.clip_model = shared_clip
        else:
            try:
                import clip as openai_clip
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self.clip_model, _ = openai_clip.load(clip_model_name, device=device)
                self.clip_model.eval()
                for p in self.clip_model.parameters():
                    p.requires_grad = False
            except ImportError:
                self.clip_model = None
                print("[FeatureExtraction] openai-clip non installé : semantic = zéros")

        self.text_proj = nn.Linear(512, embed_dim)

        # Location MLP
        self.location_proj = nn.Sequential(
            nn.Linear(4, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    # ── Appearance ────────────────────────────────────────────────────
    def extract_appearance(
        self,
        images: torch.Tensor,
        bboxes: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        images : [B, 3, H, W]
        bboxes : [B, N, 4] normalisées [0,1]  (x1,y1,x2,y2)
        → [B, N, embed_dim]
        """
        B, _, H, W = images.shape

        ctx = torch.no_grad() if self.freeze_backbone else torch.enable_grad()
        with ctx:
            feat_map = self.backbone(images)   # [B, 2048, fh, fw]
        fh, fw = feat_map.shape[2], feat_map.shape[3]

        if bboxes is None or bboxes.shape[1] == 0:
            pooled = self.backbone_pool(feat_map).view(B, 1, 2048)
            return self.appearance_proj(pooled)

        N = bboxes.shape[1]
        crops = []
        for b in range(B):
            obj_crops = []
            for n in range(N):
                # bboxes normalisées → coordonnées feature map
                x1 = float(bboxes[b, n, 0].clamp(0, 1)) * fw
                y1 = float(bboxes[b, n, 1].clamp(0, 1)) * fh
                x2 = float(bboxes[b, n, 2].clamp(0, 1)) * fw
                y2 = float(bboxes[b, n, 3].clamp(0, 1)) * fh
                gx1 = max(0, min(int(x1), fw - 1))
                gy1 = max(0, min(int(y1), fh - 1))
                gx2 = max(gx1 + 1, min(int(x2), fw))
                gy2 = max(gy1 + 1, min(int(y2), fh))
                crop = feat_map[b:b+1, :, gy1:gy2, gx1:gx2]
                crop = F.adaptive_avg_pool2d(crop, 1).view(2048)
                obj_crops.append(crop)
            crops.append(torch.stack(obj_crops, dim=0))   # [N, 2048]

        crops_tensor = torch.stack(crops, dim=0)           # [B, N, 2048]
        return self.appearance_proj(crops_tensor)           # [B, N, D]

    # ── Semantic via CLIP text ─────────────────────────────────────────
    def encode_text_prompts(self, prompts: List[str], device) -> Optional[torch.Tensor]:
        if self.clip_model is None:
            return None
        try:
            import clip as openai_clip
            tokens = openai_clip.tokenize(prompts).to(device)
            with torch.no_grad():
                feat = self.clip_model.encode_text(tokens)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            return self.text_proj(feat.float())   # [P, embed_dim]
        except Exception as e:
            print(f"[FeatureExtraction] CLIP encode_text error: {e}")
            return None

    # ── Location encoding ──────────────────────────────────────────────
    def encode_location(self, bboxes: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """bboxes [B, N, 4] normalisées → [B, N, embed_dim]"""
        if bboxes is None or bboxes.shape[1] == 0:
            return None
        return self.location_proj(bboxes)

    # ── Forward ────────────────────────────────────────────────────────
    def forward(
        self,
        images: torch.Tensor,
        bboxes: Optional[torch.Tensor] = None,
        text_prompts: Optional[List[str]] = None,
    ) -> dict:
        device     = images.device
        B          = images.shape[0]
        appearance = self.extract_appearance(images, bboxes)
        N          = appearance.shape[1]

        semantic = None
        if text_prompts:
            semantic = self.encode_text_prompts(text_prompts, device)

        location = self.encode_location(bboxes)
        if location is None:
            location = torch.zeros(B, N, self.embed_dim, device=device)

        return {
            "appearance": appearance,
            "semantic"  : semantic,
            "location"  : location,
            "motion"    : torch.zeros_like(appearance),
        }
