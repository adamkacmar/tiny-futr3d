_base_ = ['./lidar_0075v_cam_vov_aqr_sensor_drop.py']

load_from = None
resume_from = None
sensor_encoder_checkpoint = {{_base_.load_from}}
model = dict(freeze_backbone=False, img_backbone=dict(norm_eval=False))

# Provisional schedule shared by both variants. Each epoch is a snapshot.
runner = dict(max_epochs=12)
checkpoint_config = dict(interval=1, max_keep_ckpts=-1)
