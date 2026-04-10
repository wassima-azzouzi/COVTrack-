# configs/covtrack_pp_cafe.py
# Config de base pour COVTrack++ sur ton dataset cafe_ctao

_base_ = [
    '../_base_/models/faster_rcnn_r50_fpn.py',
    '../_base_/datasets/tao.py',
    '../_base_/schedules/schedule_1x.py',
    '../_base_/default_runtime.py'
]

model = dict(
    type='COVTrackPP',
    embed_dim=256,
    num_classes=3,   # individual, group1, group2
    detector=dict(
        type='FasterRCNN',
        backbone=dict(
            type='ResNet',
            depth=50,
            init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')
        ),
        roi_head=dict(
            bbox_head=dict(num_classes=3)
        )
    ),
    # On utilisera notre implémentation custom dans le tracker
)

# Dataset paths (ton cafe_ctao)
data = dict(
    train=dict(
        ann_file='data/cafe/train.json',
        img_prefix='', 
    ),
    val=dict(
        ann_file='data/cafe/test.json',
        img_prefix='',
    ),
)

# Optimisation adaptée à Tesla T4 + petit dataset
optimizer = dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001)
optimizer_config = dict(grad_clip=None)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 11]
)
runner = dict(type='EpochBasedRunner', max_epochs=12)

work_dir = 'work_dirs/covtrack_pp_cafe'
load_from = None   # on peut ajouter un pretrained plus tard
resume_from = None
