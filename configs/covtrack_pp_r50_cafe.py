# Config de base COVTrack++ pour dataset cafe_ctao
_base_ = [
    '../_base_/models/faster_rcnn_r50_fpn.py',  # ou rtm det si tu préfères
    '../_base_/datasets/tao.py',
    '../_base_/default_runtime.py'
]

model = dict(
    type='COVTrackPP',
    detector=dict(
        type='FasterRCNN',
        backbone=dict(
            type='ResNet',
            depth=50,
            init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')
        ),
        roi_head=dict(
            bbox_head=dict(num_classes=3)  # individual, group1, group2
        )
    ),
    tracker=dict(
        type='COVTrackPPTracker',
        fusion=dict(type='MultiCueAdaptiveFusion', embed_dim=256),
        # On ajoutera MGA et TCP plus tard
    )
)

data = dict(
    train=dict(ann_file='data/cafe/train.json'),
    val=dict(ann_file='data/cafe/test.json'),
)

work_dir = 'work_dirs/covtrack_pp_cafe'
