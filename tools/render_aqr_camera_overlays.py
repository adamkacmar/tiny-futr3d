#!/usr/bin/env python3
"""Draw saved AQR predictions and ground truth on original nuScenes photos."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mmdet3d.core.bbox import LiDARInstance3DBoxes


CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK',
           'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')
EDGES = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 5), (2, 3), (2, 6),
         (3, 7), (4, 5), (4, 7), (5, 6), (6, 7))


def project_edges(corners, intrinsic, width, height, near=0.1):
    """Project box edges after clipping to the camera near plane."""
    for start, end in EDGES:
        p, q = corners[[start, end]].copy()
        if p[2] < near and q[2] < near:
            continue
        if q[2] < p[2]:
            p, q = q, p
        if p[2] < near:
            p += (q - p) * ((near - p[2]) / (q[2] - p[2]))
        uvw = np.stack((p, q)) @ intrinsic.T
        uv = uvw[:, :2] / uvw[:, 2:3]
        if (uv[:, 0].max() < 0 or uv[:, 0].min() >= width
                or uv[:, 1].max() < 0 or uv[:, 1].min() >= height):
            continue
        yield uv


def draw_boxes(panel, record, camera, predicted):
    prefix = 'predicted' if predicted else 'ground_truth'
    boxes = np.asarray(record[f'{prefix}_boxes'], dtype=np.float32)
    if not boxes.size:
        return
    corners = LiDARInstance3DBoxes(boxes[:, :7]).corners.numpy()
    # Same sensor-to-LiDAR extrinsics as NuScenesDataset.get_data_info.
    rotation = np.linalg.inv(camera['sensor2lidar_rotation'])
    corners = (corners - camera['sensor2lidar_translation']) @ rotation.T
    labels = record[f'{prefix}_labels']
    scores = record['prediction_scores'] if predicted else [None] * len(labels)
    color = '#ffb444' if predicted else '#59f0a4'
    draw = ImageDraw.Draw(panel)
    for box, label, score in zip(corners, labels, scores):
        segments = list(project_edges(box, camera['cam_intrinsic'], *panel.size))
        if not segments:
            continue
        for segment in segments:
            draw.line([tuple(point) for point in segment], fill=color, width=3)
        xy = np.concatenate(segments)
        x, y = np.clip(xy.min(axis=0), [0, 0],
                       [panel.width - 1, panel.height - 1]).astype(int)
        name = record['class_names'][label]
        text = f'{name} {score:.2f}' if score is not None else name
        draw.text((int(x), int(y)), text, fill=color, stroke_width=2,
                  stroke_fill='black')


def save_overlay(record, camera, channel, output):
    with Image.open(camera['data_path']) as image:
        photo = image.convert('RGB')
    panels = [photo, photo.copy()]
    for predicted, panel in enumerate(panels):
        draw_boxes(panel, record, camera, predicted=bool(predicted))
    header = 48
    canvas = Image.new('RGB', (2 * photo.width, photo.height + header), '#151515')
    draw = ImageDraw.Draw(canvas)
    title = f'{record["scenario"]} | {channel} | {record["token"]}'
    if record['scenario'] == 'camera_drop_all':
        title += ' | Reference only: camera input was zeroed'
    draw.text((10, 7), title, fill='white')
    for index, (panel, label) in enumerate(zip(
            panels, ('Ground truth', 'Predictions (class and confidence)'))):
        canvas.paste(panel, (index * photo.width, header))
        draw.text((index * photo.width + 10, 28), label, fill='white')
    with output.open('xb') as stream:
        canvas.save(stream, format='PNG')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inspection', type=Path, nargs='+')
    parser.add_argument('--infos', type=Path,
                        default=Path('data/nuscenes/nuscenes_infos_val.pkl'))
    parser.add_argument('--camera', nargs='+', choices=CAMERAS, default=['CAM_FRONT'])
    args = parser.parse_args()

    frames = []
    for inspection in args.inspection:
        records = sorted(inspection.glob('*.json'))
        if not records:
            parser.error(f'No saved frame JSON files in {inspection}')
        for path in records:
            frames.append((path, json.loads(path.read_text(encoding='utf-8'))))
    tokens = {record['token'] for _, record in frames}
    with args.infos.open('rb') as stream:
        infos = pickle.load(stream)['infos']
    samples = {info['token']: info for info in infos if info['token'] in tokens}
    missing = tokens - samples.keys()
    if missing:
        parser.error(f'Missing validation tokens: {sorted(missing)}')

    for path, record in frames:
        for channel in args.camera:
            output = path.parent / 'camera_overlays' / f'{path.stem}_{channel}.png'
            output.parent.mkdir(exist_ok=True)
            if output.exists():
                print(f'Already exists: {output}')
                continue
            save_overlay(record, samples[record['token']]['cams'][channel],
                         channel, output)
            print(f'Saved {output}')


if __name__ == '__main__':
    main()
