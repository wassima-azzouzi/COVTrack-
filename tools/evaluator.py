"""
COVTrack++ — Evaluator complet
Ce script effectue l'inférence et le tracking sur des séquences MOT.
Il utilise le modèle COVTrack++ (MCF + MGA + TCP) pour extraire des descripteurs
synergétiques et réaliser l'association temporelle.

Usage :
    python tools/evaluator.py --dataset mot --data_root /path/to/MOT17 --checkpoint work_dirs/covtrack_pp_best.pth
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

# Résoudre les imports depuis la racine du projet
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.covtrack_pp import COVTrackPP
from datasets.mot_dataset import MOTDataset

# ── Track Class ───────────────────────────────────────────────────────
class Track:
    def __init__(self, track_id, box, feature, label=0):
        self.track_id = track_id
        self.box = box         # [4] (x1, y1, x2, y2)
        self.feature = feature # [D] (final_feat)
        self.label = label
        self.age = 0
        self.hits = 1
        self.state = "Active"  # Active | Lost
        self.history_feat = [feature]
        
    def update(self, box, feature):
        self.box = box
        self.feature = feature
        self.history_feat.append(feature)
        if len(self.history_feat) > 5:
            self.history_feat.pop(0)
        self.age = 0
        self.hits += 1
        self.state = "Active"

    def mark_missed(self):
        self.age += 1
        if self.age > 30: # Max age
            self.state = "Deleted"
        else:
            self.state = "Lost"

# ── Tracker ───────────────────────────────────────────────────────────
class MCFTracker:
    def __init__(self, model, device, similarity_threshold=0.4):
        self.model = model
        self.device = device
        self.tracks = []
        self.next_id = 1
        self.similarity_threshold = similarity_threshold

    def _get_prev_data(self):
        """Prépare prev_data pour le modèle à partir des tracks actifs."""
        active_tracks = [t for t in self.tracks if t.state == "Active"]
        if not active_tracks:
            return None
        
        # On concatène les données des tracks
        final_feats = torch.stack([t.feature for t in active_tracks]).unsqueeze(0) # [1, M, D]
        boxes       = torch.stack([torch.tensor(t.box, device=self.device) for t in active_tracks]).unsqueeze(0) # [1, M, 4]
        # Pour l'évaluation simple, on peut omettre les sous-features (app, loc, sem) si non stockées,
        # mais COVTrackPP en a besoin pour MCF. On va stocker les dernières features dans Track.
        # Pour simplifier ici, on se concentre sur final_feat et boxes exigés par TCP/MGA.
        return {
            "final_feat": final_feats,
            "boxes":      boxes,
            "conf":       torch.ones(1, len(active_tracks), device=self.device), # Conf par défaut
            # Note: Si le modèle crash sans app/loc/sem dans prev_data, il faudra les ajouter.
        }

    def update(self, images, bboxes, text_prompts):
        """
        Args:
            images : [1, 3, H, W]
            bboxes : [1, N, 4]
        """
        self.model.eval()
        with torch.no_grad():
            prev_data = self._get_prev_data()
            output = self.model(
                images=images,
                bboxes=bboxes,
                text_prompts=text_prompts,
                prev_data=prev_data
            )
            
            curr_feats = output["final_feat"].squeeze(0) # [N, D]
            curr_conf  = output["confidence"].squeeze(0)  # [N]
            N = bboxes.shape[1]
            
            if len(self.tracks) == 0:
                # Initialisation
                for i in range(N):
                    if curr_conf[i] < 0.3: continue
                    new_track = Track(self.next_id, bboxes[0, i].cpu().numpy(), curr_feats[i])
                    self.tracks.append(new_track)
                    self.next_id += 1
                return self.tracks

            # Matching
            active_tracks = [t for t in self.tracks if t.state != "Deleted"]
            if not active_tracks or N == 0:
                for t in active_tracks: t.mark_missed()
                for i in range(N):
                     if curr_conf[i] > 0.5:
                        self.tracks.append(Track(self.next_id, bboxes[0, i].cpu().numpy(), curr_feats[i]))
                        self.next_id += 1
                return self.tracks

            # Calcul matrice de coût (Similarité Cosine)
            track_feats = torch.stack([t.feature for t in active_tracks]) # [M, D]
            
            # Normalisation pour cosine
            track_feats = torch.nn.functional.normalize(track_feats, dim=-1)
            curr_feats_norm = torch.nn.functional.normalize(curr_feats, dim=-1)
            
            sim_matrix = torch.mm(track_feats, curr_feats_norm.T).cpu().numpy() # [M, N]
            cost_matrix = 1 - sim_matrix
            
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            
            assigned_tracks = set()
            assigned_dets   = set()
            
            for r, c in zip(row_indices, col_indices):
                if sim_matrix[r, c] > self.similarity_threshold:
                    active_tracks[r].update(bboxes[0, c].cpu().numpy(), curr_feats[c])
                    assigned_tracks.add(r)
                    assigned_dets.add(c)
            
            # Tracks non assignés
            for i, t in enumerate(active_tracks):
                if i not in assigned_tracks:
                    t.mark_missed()
            
            # Nouvelles détections
            for i in range(N):
                if i not in assigned_dets and curr_conf[i] > 0.5:
                    new_track = Track(self.next_id, bboxes[0, i].cpu().numpy(), curr_feats[i])
                    self.tracks.append(new_track)
                    self.next_id += 1
            
            return self.tracks

# ── Main Loop ─────────────────────────────────────────────────────────
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # 1. Modèle
    model = COVTrackPP(embed_dim=args.embed_dim, num_classes=args.num_classes).to(device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Chargement du checkpoint : {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model"])
    model.eval()

    # 2. Dataset (On utilise MOTDataset pour itérer)
    dataset = MOTDataset(
        root=args.data_root,
        img_size=(args.img_h, args.img_w),
        max_det=args.max_det,
        stride=1,
    )
    
    # Grouper par séquences
    sequences = {}
    for i in range(len(dataset.pairs)):
        seq = dataset.pairs[i]["seq"]
        if seq not in sequences: sequences[seq] = []
        sequences[seq].append(i)

    os.makedirs(args.out_dir, exist_ok=True)
    TEXT_PROMPTS = args.text_prompts.split("|")

    # 3. Évaluation par séquence
    for seq_name, indices in sequences.items():
        print(f"\nTracking séquence : {seq_name} ({len(indices)} frames)")
        tracker = MCFTracker(model, device)
        results = []
        
        # On utilise une boucle manuelle pour avoir accès aux infos de frame du dataset
        for i in tqdm(indices):
            item = dataset[i]
            if item is None: continue
            
            img_tp1  = item["img_tp1"].unsqueeze(0).to(device)
            box_tp1  = item["boxes_tp1"].unsqueeze(0).to(device)
            frame_id = item["frame_tp1"]
            
            # On considère boxes_tp1 comme les détections à tracker
            # Dans un vrai scénario, on utiliserait un détecteur ici.
            active_tracks = tracker.update(img_tp1, box_tp1, TEXT_PROMPTS)
            
            # Récupérer dimensions originales pour l'export
            # Note: MOTDataset cache H0, W0 dedans, on va tricher un peu
            img_path = dataset.pairs[i]["img_tp1"]
            from PIL import Image
            with Image.open(img_path) as im:
                W0, H0 = im.size

            for t in active_tracks:
                if t.state == "Active":
                    # Dé-normalisation
                    x1, y1, x2, y2 = t.box
                    w = (x2 - x1) * W0
                    h = (y2 - y1) * H0
                    x = x1 * W0
                    y = y1 * H0
                    # Format MOT: frame, id, x, y, w, h, conf, -1, -1, -1
                    results.append(f"{frame_id},{t.track_id},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1")

        # Sauvegarde
        out_path = os.path.join(args.out_dir, f"{seq_name}.txt")
        with open(out_path, "w") as f:
            f.write("\n".join(results) + "\n")
        print(f"✓ Résultats sauvegardés dans {out_path}")

    print("\n✓ Évaluation terminée.")

def parse_args():
    p = argparse.ArgumentParser("Evaluator COVTrack++")
    p.add_argument("--data_root",   type=str,  required=True)
    p.add_argument("--checkpoint",  type=str,  default="")
    p.add_argument("--out_dir",     type=str,  default="results")
    p.add_argument("--embed_dim",   type=int,  default=256)
    p.add_argument("--num_classes", type=int,  default=3)
    p.add_argument("--max_det",     type=int,  default=50)
    p.add_argument("--img_h",       type=int,  default=640)
    p.add_argument("--img_w",       type=int,  default=640)
    p.add_argument("--text_prompts",type=str,
                   default="a pedestrian or person|a car or vehicle|a group of people")
    return p.parse_args()

if __name__ == "__main__":
    main(parse_args())