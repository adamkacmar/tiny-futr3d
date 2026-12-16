#!/usr/bin/env python3
"""Export box predictions and AQR decisions for fixed nuScenes frames."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from nuscenes.nuscenes import NuScenes

import plugin.futr3d  # Registers the detector and pipelines.
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model
from plugin.futr3d.robustness_scenarios import dataset_overrides


ROUTES = ('lidar', 'camera', 'both')
SCENARIOS = ('clean', 'camera_drop_all', 'lidar_drop_all', 'fov60')


def save_bev(path, truth, pred, classes, bounds):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharex=True, sharey=True)
    colors = plt.get_cmap('tab10').colors
    for ax, title, result in zip(axes, ('Ground truth', 'Predictions'), (truth, pred)):
        boxes, labels = result
        corners = boxes.corners.cpu().numpy()[:, [0, 3, 7, 4, 0], :2]
        for box, label in zip(corners, labels.tolist()):
            if label >= 0:
                ax.plot(box[:, 0], box[:, 1], color=colors[label], linewidth=1)
        ax.set(xlim=(bounds[0], bounds[3]), ylim=(bounds[1], bounds[4]),
               aspect='equal', title=title, xlabel='LiDAR x (m)')
    axes[0].set_ylabel('LiDAR y (m)')
    fig.legend([Patch(color=colors[i]) for i in range(len(classes))], classes,
               loc='lower center', ncol=5, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def raw_ground_truth(nusc, token, dataset):
    lidar_token = nusc.get('sample', token)['data']['LIDAR_TOP']
    _, boxes, _ = nusc.get_sample_data(lidar_token)
    geometry, labels = [], []
    for box in boxes:
        name = dataset.NameMapping.get(box.name, box.name)
        if name in dataset.CLASSES:
            width, length, height = box.wlh
            geometry.append([*box.center, length, width, height,
                             box.orientation.yaw_pitch_roll[0]])
            labels.append(dataset.CLASSES.index(name))
    boxes = LiDARInstance3DBoxes(np.asarray(geometry).reshape(-1, 7),
                                 origin=(0.5, 0.5, 0.5))
    return boxes, np.asarray(labels)


def write_routes(token, scenario, attentions, query_writer, summary_writer):
    for index, attention in enumerate(attentions, start=1):
        snapshot = attention.query_router.last_routing
        probabilities = snapshot['probabilities'][0].cpu().numpy()
        selected = snapshot['logits'][0].argmax(dim=-1).cpu().numpy()
        reference = snapshot['reference_points'][0].float().cpu().numpy()
        bounds = np.asarray(attention.pc_range)
        reference = reference * (bounds[3:] - bounds[:3]) + bounds[:3]
        for query, (point, probs, route) in enumerate(zip(reference, probabilities, selected)):
            query_writer.writerow((token, scenario, index, query, *point, *probs,
                                   ROUTES[route]))
        for route, name in enumerate(ROUTES):
            count = int((selected == route).sum())
            summary_writer.writerow((token, scenario, index, name, count,
                                     100 * count / len(selected)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--indices', type=int, nargs='+', default=[0, 100, 1000])
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument('--score-threshold', type=float, default=0.2)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu', strict=True)
    attentions = [layer.attentions[1] for layer in
                  model.pts_bbox_head.transformer.decoder.layers]
    for attention in attentions:
        if attention.query_router is None or attention.query_router.mode != 'hard':
            raise ValueError('Inspection requires a hard AQR config')
        attention.query_router.diagnostics = True
    model = MMDataParallel(model.cuda().eval(), device_ids=[0])
    nusc = NuScenes(version='v1.0-trainval', dataroot=cfg.data.test.data_root,
                    verbose=False)

    args.out.mkdir(parents=True)
    with (args.out / 'queries.csv').open('x', newline='') as queries, \
            (args.out / 'route_summary.csv').open('x', newline='') as summary:
        query_writer = csv.writer(queries)
        query_writer.writerow(('token', 'scenario', 'layer', 'query', 'x_m',
                               'y_m', 'z_m', 'p_lidar', 'p_camera', 'p_both', 'route'))
        summary_writer = csv.writer(summary)
        summary_writer.writerow(('token', 'scenario', 'layer', 'route',
                                 'count', 'percent'))

        for scenario in args.scenarios:
            dataset = build_dataset(dataset_overrides(scenario)['test'])
            for index in args.indices:
                if not 0 <= index < len(dataset):
                    raise ValueError(f'Validation index out of range: {index}')
                token = dataset.data_infos[index]['token']
                batch = collate([dataset[index]], samples_per_gpu=1)
                with torch.no_grad():
                    pred = model(return_loss=False, rescale=True, **batch)[0]['pts_bbox']
                keep = pred['scores_3d'] >= args.score_threshold
                truth = raw_ground_truth(nusc, token, dataset)
                filtered = (pred['boxes_3d'][keep], pred['labels_3d'][keep])
                frame = args.out / f'{scenario}_{token}'
                save_bev(frame.with_suffix('.png'), truth, filtered,
                         dataset.CLASSES, cfg.point_cloud_range)
                frame.with_suffix('.json').write_text(json.dumps(dict(
                    token=token, scenario=scenario, class_names=dataset.CLASSES,
                    checkpoint=args.checkpoint, score_threshold=args.score_threshold,
                    ground_truth_boxes=truth[0].tensor.tolist(),
                    ground_truth_labels=truth[1].tolist(),
                    predicted_boxes=filtered[0].tensor.tolist(),
                    predicted_labels=filtered[1].tolist(),
                    prediction_scores=pred['scores_3d'][keep].tolist()), indent=2))
                write_routes(token, scenario, attentions, query_writer, summary_writer)
                print(f'Saved {scenario} validation frame {index}: {token}', flush=True)


if __name__ == '__main__':
    main()
