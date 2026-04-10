"""
Dataset MOT générique (MOT17, MOT20, PersonPath22…)
Compatible avec tout dossier suivant la structure MOTChallenge.

Structure attendue :
    root/
      seq1/
        img1/
          000001.jpg
          000002.jpg
        gt/
          gt.txt          (format MOT: frame,id,x,y,w,h,conf,cls,vis)
      seq2/
        ...
"""

import os
import csv
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from typing import Optional, Tuple, List, Dict


class MOTDataset(Dataset):
    """
    Retourne des paires de frames consécutives (t, t+1) avec leurs bboxes
    normalisées en [0,1].

    Paramètres:
        root          : chemin vers le dossier racine des séquences
        img_size      : (H, W) de redimensionnement
        max_det       : nombre max de détections par frame (padding/truncation)
        stride        : pas entre paires (1 = toutes les paires consécutives)
        split         : 'train' ou 'val'
    """

    def __init__(
        self,
        root: str,
        img_size: Tuple[int, int] = (640, 640),
        max_det: int              = 50,
        stride: int               = 1,
        split: str                = "train",
    ):
        self.root     = root
        self.img_size = img_size
        self.max_det  = max_det
        self.stride   = stride

        self.pairs: List[Dict] = []
        self._build_index()

    # ── Indexation ────────────────────────────────────────────────────
    def _build_index(self):
        for seq in sorted(os.listdir(self.root)):
            seq_dir = os.path.join(self.root, seq)
            img_dir = os.path.join(seq_dir, "img1")
            gt_file = os.path.join(seq_dir, "gt", "gt.txt")

            if not os.path.isdir(img_dir):
                continue

            # Charger GT si disponible
            gt = self._load_gt(gt_file) if os.path.exists(gt_file) else {}

            frames = sorted([
                os.path.join(img_dir, f)
                for f in os.listdir(img_dir)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))
            ])

            for i in range(0, len(frames) - 1, self.stride):
                self.pairs.append({
                    "img_t":    frames[i],
                    "img_tp1":  frames[i + 1],
                    "frame_t":  i + 1,
                    "frame_tp1": i + 2,
                    "gt":       gt,
                    "seq":      seq,
                })

    def _load_gt(self, gt_file: str) -> Dict[int, np.ndarray]:
        """Retourne un dict frame_id → array [N, 6] (id,x,y,w,h,cls)"""
        gt: Dict[int, list] = {}
        with open(gt_file) as f:
            for row in csv.reader(f):
                if not row or row[0].startswith("#"):
                    continue
                frame = int(row[0])
                tid   = int(row[1])
                x, y, w, h = float(row[2]), float(row[3]), float(row[4]), float(row[5])
                conf  = float(row[6]) if len(row) > 6 else 1.0
                cls   = int(row[7])   if len(row) > 7 else 1
                if conf < 0.5:
                    continue
                gt.setdefault(frame, []).append([tid, x, y, w, h, cls])
        return {k: np.array(v, dtype=np.float32) for k, v in gt.items()}

    # ── Helpers ───────────────────────────────────────────────────────
    def _load_image(self, path: str) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        W0, H0 = img.size
        img = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        tensor = TF.to_tensor(img)   # [3, H, W]  valeurs [0,1]
        return tensor, H0, W0

    def _get_boxes(
        self,
        gt: Dict,
        frame_id: int,
        orig_H: int,
        orig_W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Retourne boxes[N,4] normalisées, ids[N], labels[N]"""
        if frame_id not in gt or len(gt[frame_id]) == 0:
            return (
                torch.zeros(0, 4),
                torch.zeros(0, dtype=torch.long),
                torch.zeros(0, dtype=torch.long),
            )

        rows  = gt[frame_id]
        ids   = torch.tensor(rows[:, 0], dtype=torch.long)
        cls   = torch.tensor(rows[:, 5], dtype=torch.long)

        # xywh → x1y1x2y2 normalisé
        x1 = rows[:, 1] / orig_W
        y1 = rows[:, 2] / orig_H
        x2 = (rows[:, 1] + rows[:, 3]) / orig_W
        y2 = (rows[:, 2] + rows[:, 4]) / orig_H
        boxes = torch.tensor(
            np.stack([x1, y1, x2, y2], axis=1), dtype=torch.float32
        ).clamp(0, 1)
        return boxes, ids, cls

    def _pad_or_truncate(
        self, boxes: torch.Tensor, ids: torch.Tensor, cls: torch.Tensor
    ):
        N = len(boxes)
        M = self.max_det
        if N >= M:
            return boxes[:M], ids[:M], cls[:M]
        pad = M - N
        boxes = torch.cat([boxes, torch.zeros(pad, 4)], dim=0)
        ids   = torch.cat([ids,   torch.zeros(pad, dtype=torch.long)], dim=0)
        cls   = torch.cat([cls,   torch.zeros(pad, dtype=torch.long)], dim=0)
        return boxes, ids, cls

    # ── __getitem__ ───────────────────────────────────────────────────
    def __getitem__(self, idx: int) -> Optional[Dict]:
        item = self.pairs[idx]
        try:
            img_t,   H0, W0 = self._load_image(item["img_t"])
            img_tp1, _,  _  = self._load_image(item["img_tp1"])

            gt = item["gt"]
            b_t,   ids_t,   cls_t   = self._get_boxes(gt, item["frame_t"],    H0, W0)
            b_tp1, ids_tp1, cls_tp1 = self._get_boxes(gt, item["frame_tp1"],  H0, W0)

            b_t,   ids_t,   cls_t   = self._pad_or_truncate(b_t,   ids_t,   cls_t)
            b_tp1, ids_tp1, cls_tp1 = self._pad_or_truncate(b_tp1, ids_tp1, cls_tp1)

            return {
                "img_t":    img_t,
                "img_tp1":  img_tp1,
                "boxes_t":  b_t,
                "boxes_tp1": b_tp1,
                "ids_t":    ids_t,
                "ids_tp1":  ids_tp1,
                "labels_t": cls_t,
                "labels_tp1": cls_tp1,
                "seq":      item["seq"],
            }
        except Exception as e:
            print(f"[MOTDataset] Erreur index {idx}: {e}")
            return None

    def __len__(self) -> int:
        return len(self.pairs)
