"""Convert legacy nuScenes training boxes after checking raw annotations."""

import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
from pyquaternion import Quaternion


def verify_boxes(infos, annotations, legacy):
    """Compare boxes in uniformly spaced keyframes against raw nuScenes."""
    indices = np.linspace(0, len(infos) - 1, num=min(64, len(infos)), dtype=int)
    samples = [infos[i] for i in indices]
    by_token = {info['token']: [] for info in samples}
    for annotation in annotations:
        token = annotation['sample_token']
        if token in by_token:
            by_token[token].append(annotation)

    checked = 0
    for info in samples:
        raw_boxes = by_token[info['token']]
        if not raw_boxes:
            continue
        global_to_ego = Quaternion(info['ego2global_rotation']).inverse
        ego_to_lidar = Quaternion(info['lidar2ego_rotation']).inverse
        centers = np.array([
            ego_to_lidar.rotate(
                global_to_ego.rotate(
                    np.asarray(box['translation']) - info['ego2global_translation'])
                - info['lidar2ego_translation'])
            for box in raw_boxes
        ])
        for box in info['gt_boxes']:
            distances = np.linalg.norm(centers - box[:3], axis=1)
            matches = np.flatnonzero(distances < 0.01)
            if len(matches) != 1:
                continue
            raw_box = raw_boxes[matches[0]]
            width, length, height = raw_box['size']
            yaw = (ego_to_lidar * global_to_ego *
                   Quaternion(raw_box['rotation'])).yaw_pitch_roll[0]
            if abs(width - length) < 0.2:
                continue
            dims = (width, length, height) if legacy else (length, width, height)
            expected_yaw = -yaw - np.pi / 2 if legacy else yaw
            yaw_error = (box[6] - expected_yaw + np.pi) % (2 * np.pi) - np.pi
            if not np.allclose(box[3:6], dims, atol=1e-3, rtol=0) or abs(yaw_error) > 1e-3:
                convention = 'legacy' if legacy else 'FUTR3D'
                raise ValueError(f'{info["token"]}: box does not match {convention}')
            checked += 1
    if checked < 100:
        raise ValueError(f'Only {checked} boxes matched raw annotations, expected at least 100')
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('annotations', type=Path, help='Raw sample_annotation.json')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    with args.source.open('rb') as stream:
        data = pickle.load(stream)
    with args.annotations.open() as stream:
        annotations = json.load(stream)

    infos = data['infos']
    checked = verify_boxes(infos, annotations, legacy=True)
    print(f'Confirmed legacy convention on {checked} boxes', flush=True)
    for info in infos:
        boxes = info['gt_boxes'].copy()
        boxes[:, [3, 4]] = boxes[:, [4, 3]]
        boxes[:, 6] = (-boxes[:, 6] + np.pi / 2) % (2 * np.pi) - np.pi
        info['gt_boxes'] = boxes
    checked = verify_boxes(infos, annotations, legacy=False)
    print(f'Confirmed FUTR3D convention on {checked} converted boxes', flush=True)

    # Publish only a complete pickle and refuse to replace any existing file.
    with tempfile.NamedTemporaryFile(dir=args.output.parent) as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.link(stream.name, args.output)
    print(f'Wrote {len(infos)} samples to {args.output}')


if __name__ == '__main__':
    main()
