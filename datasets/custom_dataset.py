"""
Dataset personnalisé — pour vos propres vidéos/annotations.
Formats supportés :
  - Dossier d'images + fichier annotations.json
  - Annotations JSON format COCO-tracking simplifié
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from typing import Optional, Dict, Tuple, List


class CustomVideoDataset(Dataset):
    """
    Dataset générique pour vos propres données vidéo.

    Format annotations.json attendu :
    {
      "sequences": [
        {
          "name": "seq01",
          "frames": [
            {
              "file": "seq01/000001.jpg",
              "annotations": [
                {"id": 1, "bbox": [x1, y1, x2, y2], "category_id": 0}
              ]
            },
            ...
          ]
        }
      ]
    }

    Les bboxes peuvent être absolues (le dataset les normalise automatiquement).
    """

    def __init__(
        self,
        img_root:     str,
        ann_file:     str,
        img_size:     Tuple[int, int] = (640, 640),
        max_det:      int             = 50,
        stride:       int             = 1,
        num_classes:  int             = 3,
    ):
        self.img_root    = img_root
        self.img_size    = img_size
        self.max_det     = max_det
        self.stride      = stride
        self.num_classes = num_classes

        with open(ann_file) as f:
            self.ann = json.load(f)

        self.pairs: List[Dict] = []
        self._build_index()

    def _build_index(self):
        for seq in self.ann.get("sequences", []):
            frames = seq.get("frames", [])
            for i in range(0, len(frames) - 1, self.stride):
                self.pairs.append({
                    "frame_t":   frames[i],
                    "frame_tp1": frames[i + 1],
                    "seq":       seq["name"],
                })

    def _load_image(self, rel_path: str):
        full = os.path.join(self.img_root, rel_path)
        img  = Image.open(full).convert("RGB")
        W0, H0 = img.size
        img  = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        return TF.to_tensor(img), H0, W0

    def _parse_frame(self, frame_dict: dict, H0: int, W0: int):
        anns  = frame_dict.get("annotations", [])
        if not anns:
            return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)

        boxes, ids, labels = [], [], []
        for a in anns:
            b   = a["bbox"]
            x1  = min(b[0], b[2]) / W0
            y1  = min(b[1], b[3]) / H0
            x2  = max(b[0], b[2]) / W0
            y2  = max(b[1], b[3]) / H0
            boxes.append([np.clip(x1,0,1), np.clip(y1,0,1), np.clip(x2,0,1), np.clip(y2,0,1)])
            ids.append(a.get("id", 0))
            labels.append(a.get("category_id", 0))

        return (
            torch.tensor(boxes,  dtype=torch.float32),
            torch.tensor(ids,    dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    def _pad(self, boxes, ids, cls):
        N, M = len(boxes), self.max_det
        if N >= M:
            return boxes[:M], ids[:M], cls[:M]
        p = M - N
        return (torch.cat([boxes, torch.zeros(p, 4)]),
                torch.cat([ids,   torch.zeros(p, dtype=torch.long)]),
                torch.cat([cls,   torch.zeros(p, dtype=torch.long)]))

    def __getitem__(self, idx):
        item = self.pairs[idx]
        try:
            img_t,   H0, W0 = self._load_image(item["frame_t"]["file"])
            img_tp1, _,  _  = self._load_image(item["frame_tp1"]["file"])
            b_t,   ids_t,   cls_t   = self._parse_frame(item["frame_t"],   H0, W0)
            b_tp1, ids_tp1, cls_tp1 = self._parse_frame(item["frame_tp1"], H0, W0)
            b_t,   ids_t,   cls_t   = self._pad(b_t,   ids_t,   cls_t)
            b_tp1, ids_tp1, cls_tp1 = self._pad(b_tp1, ids_tp1, cls_tp1)
            return {
                "img_t":     img_t, "img_tp1": img_tp1,
                "boxes_t":   b_t,   "boxes_tp1": b_tp1,
                "ids_t":     ids_t, "ids_tp1":   ids_tp1,
                "labels_t":  cls_t, "labels_tp1": cls_tp1,
                "seq": item["seq"],
            }
        except Exception as e:
            print(f"[CustomDataset] Erreur idx={idx}: {e}")
            return None

    def __len__(self):
        return len(self.pairs)
