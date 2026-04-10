"""
BDD100K Multi-Object Tracking Dataset
Structure attendue :
    root/
      images/track/train/   (ou val/)
        seq1/
          0000001.jpg ...
      labels/track/train/   (ou val/)
        seq1.json
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from typing import Optional, Dict, Tuple, List


BDD100K_CLASSES = {
    "pedestrian": 0, "rider": 1, "car": 2, "truck": 3,
    "bus": 4, "train": 5, "motorcycle": 6, "bicycle": 7,
}


class BDD100KDataset(Dataset):
    """
    Dataset BDD100K MOT — paires de frames consécutives.

    Paramètres:
        root   : chemin racine du dataset BDD100K
        split  : 'train' ou 'val'
        img_size, max_det, stride : identiques à MOTDataset
    """

    def __init__(
        self,
        root: str,
        split: str                = "train",
        img_size: Tuple[int, int] = (640, 640),
        max_det: int              = 50,
        stride: int               = 1,
    ):
        self.root     = root
        self.split    = split
        self.img_size = img_size
        self.max_det  = max_det
        self.stride   = stride

        self.img_root = os.path.join(root, "images", "track", split)
        self.lbl_root = os.path.join(root, "labels", "track", split)

        self.pairs: List[Dict] = []
        self._build_index()

    def _build_index(self):
        if not os.path.isdir(self.img_root):
            raise FileNotFoundError(f"BDD100K images non trouvées : {self.img_root}")

        for seq in sorted(os.listdir(self.img_root)):
            seq_img_dir = os.path.join(self.img_root, seq)
            lbl_file    = os.path.join(self.lbl_root, seq + ".json")

            if not os.path.isdir(seq_img_dir):
                continue

            gt = self._load_gt(lbl_file) if os.path.exists(lbl_file) else {}

            frames = sorted([
                os.path.join(seq_img_dir, f)
                for f in os.listdir(seq_img_dir)
                if f.lower().endswith((".jpg", ".png"))
            ])

            frame_names = [os.path.splitext(os.path.basename(f))[0] for f in frames]

            for i in range(0, len(frames) - 1, self.stride):
                self.pairs.append({
                    "img_t":      frames[i],
                    "img_tp1":    frames[i + 1],
                    "fname_t":    frame_names[i],
                    "fname_tp1":  frame_names[i + 1],
                    "gt":         gt,
                    "seq":        seq,
                })

    def _load_gt(self, lbl_file: str) -> Dict[str, list]:
        with open(lbl_file) as f:
            data = json.load(f)
        gt: Dict[str, list] = {}
        for frame_ann in data:
            fname  = os.path.splitext(frame_ann.get("name", ""))[0]
            labels = frame_ann.get("labels", []) or []
            objs   = []
            for lbl in labels:
                if "box2d" not in lbl:
                    continue
                b    = lbl["box2d"]
                cat  = lbl.get("category", "car")
                tid  = lbl.get("id", 0)
                cls  = BDD100K_CLASSES.get(cat, 0)
                objs.append([tid, b["x1"], b["y1"], b["x2"], b["y2"], cls])
            if objs:
                gt[fname] = objs
        return gt

    def _load_image(self, path: str):
        img  = Image.open(path).convert("RGB")
        W0, H0 = img.size
        img  = img.resize((self.img_size[1], self.img_size[0]), Image.BILINEAR)
        return TF.to_tensor(img), H0, W0

    def _get_boxes(self, gt, fname, H0, W0):
        if fname not in gt:
            return torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
        rows  = np.array(gt[fname], dtype=np.float32)
        ids   = torch.tensor(rows[:, 0], dtype=torch.long)
        cls   = torch.tensor(rows[:, 5], dtype=torch.long)
        # x1y1x2y2 → normaliser
        x1 = (rows[:, 1] / W0).clip(0, 1)
        y1 = (rows[:, 2] / H0).clip(0, 1)
        x2 = (rows[:, 3] / W0).clip(0, 1)
        y2 = (rows[:, 4] / H0).clip(0, 1)
        boxes = torch.tensor(np.stack([x1, y1, x2, y2], axis=1), dtype=torch.float32)
        return boxes, ids, cls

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
            img_t,   H0, W0 = self._load_image(item["img_t"])
            img_tp1, _,  _  = self._load_image(item["img_tp1"])
            gt = item["gt"]
            b_t,   ids_t,   cls_t   = self._get_boxes(gt, item["fname_t"],   H0, W0)
            b_tp1, ids_tp1, cls_tp1 = self._get_boxes(gt, item["fname_tp1"], H0, W0)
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
            print(f"[BDD100K] Erreur idx={idx}: {e}")
            return None

    def __len__(self):
        return len(self.pairs)
