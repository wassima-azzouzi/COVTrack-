"""
Script d'entraînement COVTrack++ — version corrigée et complète
Usage :
    python tools/train.py --dataset mot --data_root /path/to/MOT17 --epochs 20
    python tools/train.py --dataset bdd --data_root /path/to/BDD100K --epochs 20
    python tools/train.py --dataset custom --data_root /path/imgs --ann_file /path/ann.json

Sur Google Colab :
    !python tools/train.py --dataset mot --data_root /content/MOT17/train \\
        --epochs 10 --batch_size 2 --embed_dim 256
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Résoudre les imports depuis la racine du projet
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.covtrack_pp import COVTrackPP
from models.loss.association_loss import association_loss


# ── Collate : filtre les items None ───────────────────────────────────
def collate_fn(batch):
    return [x for x in batch if x is not None]


# ── Boucle d'entraînement principale ──────────────────────────────────
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # Dataset
    if args.dataset == "mot":
        from datasets.mot_dataset import MOTDataset
        dataset = MOTDataset(
            root=args.data_root,
            img_size=(args.img_h, args.img_w),
            max_det=args.max_det,
            stride=args.stride,
        )
    elif args.dataset == "bdd":
        from datasets.bdd100k_dataset import BDD100KDataset
        dataset = BDD100KDataset(
            root=args.data_root,
            split=args.split,
            img_size=(args.img_h, args.img_w),
            max_det=args.max_det,
            stride=args.stride,
        )
    elif args.dataset == "custom":
        from datasets.custom_dataset import CustomVideoDataset
        dataset = CustomVideoDataset(
            img_root=args.data_root,
            ann_file=args.ann_file,
            img_size=(args.img_h, args.img_w),
            max_det=args.max_det,
            stride=args.stride,
            num_classes=args.num_classes,
        )
    else:
        raise ValueError(f"Dataset inconnu : {args.dataset}. Choisir parmi : mot, bdd, custom")

    print(f"Dataset : {args.dataset} | {len(dataset)} paires de frames")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # Modèle
    model = COVTrackPP(embed_dim=args.embed_dim, num_classes=args.num_classes).to(device)
    print(f"Paramètres entraînables : {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Optimiseur
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    os.makedirs(args.work_dir, exist_ok=True)
    best_loss = float("inf")

    TEXT_PROMPTS = args.text_prompts.split("|")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches  = 0
        n_skipped  = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", dynamic_ncols=True)

        for batch in pbar:
            if not batch:
                continue

            optimizer.zero_grad()
            batch_losses = []

            for item in batch:
                try:
                    img_t   = item["img_t"].unsqueeze(0).to(device)
                    img_tp1 = item["img_tp1"].unsqueeze(0).to(device)
                    boxes_t   = item["boxes_t"].unsqueeze(0).to(device)
                    boxes_tp1 = item["boxes_tp1"].unsqueeze(0).to(device)

                    if boxes_t.shape[1] == 0 or boxes_tp1.shape[1] == 0:
                        n_skipped += 1
                        continue

                    # Forward frame t
                    out_t = model(
                        images=img_t,
                        bboxes=boxes_t,
                        text_prompts=TEXT_PROMPTS,
                        prev_data=None,
                    )

                    # Préparer prev_data pour frame t+1
                    prev_data = {
                        "final_feat": out_t["final_feat"].detach(),
                        "conf":       out_t["confidence"].detach(),
                        "boxes":      boxes_t.detach(),
                        "labels":     item["labels_t"].unsqueeze(0).to(device),
                        "appearance": out_t["features"]["appearance"].detach(),
                        "location":   out_t["features"]["location"].detach(),
                        "semantic":   out_t["semantic"].detach(),
                    }

                    # Forward frame t+1
                    out_tp1 = model(
                        images=img_tp1,
                        bboxes=boxes_tp1,
                        text_prompts=TEXT_PROMPTS,
                        prev_data=prev_data,
                    )

                    # Loss d'association (avec IDs si disponibles)
                    ids_t   = item.get("ids_t")
                    ids_tp1 = item.get("ids_tp1")

                    loss = association_loss(
                        feat_t=out_t["final_feat"],
                        feat_tp1=out_tp1["final_feat"],
                        device=device,
                        temperature=args.temperature,
                        inst_ids_t=ids_t.tolist()   if ids_t   is not None else None,
                        inst_ids_tp1=ids_tp1.tolist() if ids_tp1 is not None else None,
                    )

                    if loss is None or not torch.isfinite(loss):
                        n_skipped += 1
                        continue

                    batch_losses.append(loss)

                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    n_skipped += 1

            if batch_losses:
                total_loss = torch.stack(batch_losses).mean()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                optimizer.step()
                epoch_loss += total_loss.item()
                n_batches  += 1
                pbar.set_postfix(
                    loss=f"{total_loss.item():.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    skip=n_skipped,
                )

        scheduler.step()
        avg = epoch_loss / max(n_batches, 1)
        print(f"\nEpoch {epoch:03d} | Loss={avg:.4f} | Batches={n_batches} | Skipped={n_skipped}")

        # Sauvegarde
        ckpt_path = os.path.join(args.work_dir, f"covtrack_pp_epoch{epoch:03d}.pth")
        torch.save({
            "epoch":      epoch,
            "model":      model.state_dict(),
            "optimizer":  optimizer.state_dict(),
            "loss":       avg,
            "args":       vars(args),
        }, ckpt_path)

        if avg > 0 and avg < best_loss:
            best_loss = avg
            best_path = os.path.join(args.work_dir, "covtrack_pp_best.pth")
            torch.save({
                "epoch": epoch, "model": model.state_dict(), "loss": avg
            }, best_path)
            print(f"   ✓ Meilleur modèle sauvegardé → {best_path}")

    print("\n✓ Entraînement terminé.")
    print(f"  Meilleure loss : {best_loss:.4f}")
    print(f"  Checkpoints    : {args.work_dir}/")


# ── Argparse ──────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser("Entraînement COVTrack++")
    p.add_argument("--dataset",     type=str,  default="mot",   help="mot | bdd | custom")
    p.add_argument("--data_root",   type=str,  required=True,   help="Chemin racine dataset")
    p.add_argument("--ann_file",    type=str,  default="",      help="Annotations JSON (custom uniquement)")
    p.add_argument("--split",       type=str,  default="train", help="train | val")
    p.add_argument("--work_dir",    type=str,  default="work_dirs")
    p.add_argument("--epochs",      type=int,  default=20)
    p.add_argument("--batch_size",  type=int,  default=2)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--weight_decay",type=float, default=1e-4)
    p.add_argument("--grad_clip",   type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--embed_dim",   type=int,  default=256)
    p.add_argument("--num_classes", type=int,  default=3)
    p.add_argument("--max_det",     type=int,  default=50)
    p.add_argument("--img_h",       type=int,  default=640)
    p.add_argument("--img_w",       type=int,  default=640)
    p.add_argument("--stride",      type=int,  default=1)
    p.add_argument("--num_workers", type=int,  default=2)
    p.add_argument("--text_prompts",type=str,
                   default="a pedestrian or person|a car or vehicle|a group of people",
                   help="Prompts séparés par | (un par classe)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
