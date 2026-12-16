"""Initialize FUTR3D's sensor feature extractors from a local checkpoint."""

import torch


ENCODER_MODULES = (
    'img_backbone', 'img_neck', 'pts_voxel_encoder', 'pts_middle_encoder',
    'pts_backbone', 'pts_neck',
)


def load_sensor_encoders(model, filename, logger):
    checkpoint = torch.load(filename, map_location='cpu')
    source = {
        (key[7:] if key.startswith('module.') else key): value
        for key, value in checkpoint.get('state_dict', checkpoint).items()
    }

    prefixes = tuple(f'{name}.' for name in ENCODER_MODULES)
    target = {
        key: value for key, value in model.state_dict().items()
        if key.startswith(prefixes)
    }
    if not target:
        raise ValueError('No FUTR3D sensor feature extractor tensors found')
    # Older checkpoints may omit PyTorch's BatchNorm counter buffers.
    missing = [
        key for key in target if key not in source
        and not key.endswith('.num_batches_tracked')
    ]
    mismatched = [
        key for key, value in target.items() if key in source
        and source[key].shape != value.shape
    ]
    if missing or mismatched:
        raise ValueError(
            f'Incompatible sensor encoders in {filename}. '
            f'Missing keys: {missing}. Shape mismatches: {mismatched}.')

    selected = {key: source[key] for key in target if key in source}
    model.load_state_dict(selected, strict=False)
    for name in ENCODER_MODULES:
        count = sum(key.startswith(f'{name}.') for key in selected)
        logger.info('Sensor encoder initialization: %s (%d tensors)', name, count)
    logger.info('Loaded %d sensor tensors from %s', len(selected), filename)
