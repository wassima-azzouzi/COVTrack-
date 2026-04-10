# Config standalone COVTrack++ — BDD100K
MODEL = dict(embed_dim=256, num_classes=8)
TRAIN = dict(
    epochs=20, batch_size=2, lr=1e-4, weight_decay=1e-4,
    img_h=640, img_w=640, max_det=50, stride=1,
    temperature=0.07, grad_clip=1.0,
)
TEXT_PROMPTS = "pedestrian|rider|car|truck|bus|train|motorcycle|bicycle"
