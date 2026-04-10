"""
Open-Vocabulary Semantic Cue via CLIP — version corrigée
Correction : CLIP n'est plus chargé deux fois si shared_clip est fourni
"""
import torch
import torch.nn as nn
from typing import List, Optional


class OpenVocabSemanticCue(nn.Module):
    def __init__(self, embed_dim: int = 256, clip_model: str = "ViT-B/32", shared_clip=None):
        super().__init__()
        self.embed_dim = embed_dim

        if shared_clip is not None:
            self.clip_model = shared_clip
            self.preprocess = None
        else:
            try:
                import clip
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self.clip_model, self.preprocess = clip.load(clip_model, device=device)
                self.clip_model.eval()
                for p in self.clip_model.parameters():
                    p.requires_grad = False
            except ImportError:
                self.clip_model = None
                self.preprocess = None

        self.proj = nn.Linear(512, embed_dim) if embed_dim != 512 else nn.Identity()

    def encode_text_prompts(self, prompts: List[str]) -> Optional[torch.Tensor]:
        if self.clip_model is None:
            return None
        import clip
        device = next(self.clip_model.parameters()).device
        with torch.no_grad():
            tokens = clip.tokenize(prompts).to(device)
            feat   = self.clip_model.encode_text(tokens)
            feat   = feat / feat.norm(dim=-1, keepdim=True)
        return self.proj(feat.float())

    def encode_image_crops(self, image_crops: torch.Tensor) -> Optional[torch.Tensor]:
        if self.clip_model is None:
            return None
        B, N, C, H, W = image_crops.shape
        crops = image_crops.view(B * N, C, H, W)
        with torch.no_grad():
            feat = self.clip_model.encode_image(crops)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        return self.proj(feat.float()).view(B, N, -1)

    def forward(self, image_crops=None, text_prompts=None):
        if text_prompts is not None:
            return self.encode_text_prompts(text_prompts)
        elif image_crops is not None:
            return self.encode_image_crops(image_crops)
        raise ValueError("Fournir image_crops ou text_prompts")
