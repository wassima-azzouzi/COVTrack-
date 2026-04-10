# COVTrack++

Implémentation corrigée de COVTrack++ pour le tracking multi-personnes.
Architecture : MCF + MGA + TCP (Synergistic Paradigm).

## Corrections appliquées

| Bug | Fichier | Correction |
|-----|---------|------------|
| Signature TCP incompatible | covtrack_pp.py | Args alignés avec tcp/temporal_confidence_propagation.py |
| Dépacking TCP (3 valeurs ≠ 1) | covtrack_pp.py | Suppression du dépack inutile |
| Semantic shape [P,D] ≠ [B,N,D] | covtrack_pp.py | Reshape/expand avant MCF |
| Double classe MGA dans même fichier | mga/ | Classe unique dans multi_granularity_aggregation.py |
| Appel MGA sans bboxes | covtrack_pp.py | bboxes passées correctement |
| Triple boucle Python non-vectorisée | mga/, tcp/ | Opérations tenseur GPU vectorisées |
| max() Python sur tenseurs GPU | tcp/ | torch.maximum() et torch.clamp() |
| print() module-level | mcf/, mga/, loss/ | Supprimés |
| CLIP chargé deux fois | feature_extraction/ | shared_clip injectable |
| association_loss dupliquée | loss/, train.py | Implémentation unifiée canonique |
| train(dataset=None) → crash | tools/train.py | Script avec argparse complet |
| clip absent de requirements | requirements.txt | Ajout openai/CLIP |
| Configs _base_ inexistants | configs/ | Configs standalone sans héritage |
| Aucun dataset défini | datasets/ | MOTDataset, BDD100KDataset, CustomVideoDataset |

## Installation

```bash
pip install -r requirements.txt
```

## Datasets supportés

### MOT17 / MOT20 (format MOTChallenge)
```
data/MOT17/train/
  MOT17-02/
    img1/  *.jpg
    gt/gt.txt
  ...
```

### BDD100K
```
data/BDD100K/
  images/track/train/  seq/*.jpg
  labels/track/train/  seq.json
```

### Dataset personnalisé
Créer un fichier `annotations.json` :
```json
{
  "sequences": [{
    "name": "seq01",
    "frames": [
      {"file": "seq01/000001.jpg", "annotations": [
        {"id": 1, "bbox": [x1, y1, x2, y2], "category_id": 0}
      ]},
      ...
    ]
  }]
}
```

## Entraînement

### MOT17
```bash
python tools/train.py \
  --dataset mot \
  --data_root data/MOT17/train \
  --epochs 20 \
  --batch_size 2 \
  --embed_dim 256 \
  --num_classes 1 \
  --text_prompts "a pedestrian"
```

### BDD100K
```bash
python tools/train.py \
  --dataset bdd \
  --data_root data/BDD100K \
  --epochs 20 \
  --batch_size 2 \
  --num_classes 8 \
  --text_prompts "pedestrian|rider|car|truck|bus|train|motorcycle|bicycle"
```

### Dataset personnalisé
```bash
python tools/train.py \
  --dataset custom \
  --data_root data/my_videos/images \
  --ann_file data/my_videos/annotations.json \
  --epochs 30 \
  --num_classes 3 \
  --text_prompts "person sitting|person standing|group of people"
```

## Sur Google Colab

```python
# Cloner et installer
!git clone https://github.com/<votre_fork>/covtrackpp.git
%cd covtrackpp
!pip install -r requirements.txt

# Télécharger MOT17 (exemple)
!wget https://motchallenge.net/data/MOT17.zip -O /content/MOT17.zip
!unzip -q /content/MOT17.zip -d /content/

# Lancer l'entraînement
!python tools/train.py \
    --dataset mot \
    --data_root /content/MOT17/train \
    --epochs 10 \
    --batch_size 2 \
    --work_dir /content/work_dirs
# Evaluation 
!python tools/evaluator.py \
  --dataset bdd \
  --data_root /content/BDD100K \
  --split val \
  --checkpoint work_dirs/covtrack_pp_best.pth \
  --text_prompts "pedestrian|rider|car|truck|bus|train|motorcycle|bicycle"
```

## Structure du projet

```
covtrackpp/
├── models/
│   ├── covtrack_pp.py              # Modèle principal (corrigé)
│   ├── feature_extraction/         # ResNet50 + CLIP
│   ├── mcf/                        # Multi-Cue Adaptive Fusion
│   ├── mga/                        # Multi-Granularity Aggregation (vectorisé)
│   ├── tcp/                        # Temporal Confidence Propagation
│   ├── loss/                       # Association loss unifiée
│   └── semantic/                   # Open-vocabulary semantic cue
├── datasets/
│   ├── mot_dataset.py              # MOT17/MOT20
│   ├── bdd100k_dataset.py          # BDD100K
│   └── custom_dataset.py           # Dataset personnalisé
├── tools/
│   └── train.py                    # Script d'entraînement complet
├── configs/                        # Configs standalone
├── requirements.txt
└── README.md
```
