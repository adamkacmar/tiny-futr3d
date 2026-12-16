_base_ = ['./lidar_0075v_cam_vov_aqr_encoder_init.py']

train_pipeline = {{_base_.train_pipeline_without_sensor_drop}}
data = dict(train=dict(pipeline=train_pipeline))
