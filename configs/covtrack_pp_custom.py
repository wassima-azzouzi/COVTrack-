# Config standalone COVTrack++ — Dataset personnalisé (ex: Café)
MODEL = dict(embed_dim=256, num_classes=3)
TRAIN = dict(
    epochs=30, batch_size=2, lr=5e-5, weight_decay=1e-4,
    img_h=640, img_w=640, max_det=30, stride=1,
    temperature=0.07, grad_clip=1.0,
)
TEXT_PROMPTS = "individual sitting alone|group of customers at table|person standing"
