# Tiny-FUTR3D encoder-initialized training plan

## Goal and starting point

Train the MAFS+AQR fusion and detection stack on nuScenes with fresh weights while reusing pretrained camera and LiDAR feature extractors. The six-epoch experiment initialized the existing detector from a full FUTR3D checkpoint and fine-tuned it with AQR and sensor dropout. Keep those results as a reference for that initialization protocol.

The local `mafs-aqr-scratch` branch starts at `5f2947ca71f924c9d28537b7e24d2ed59fe018a2` on `mafs-aqr`. The immediate deadline is the supervisor meeting in two days. The reported PERUN balance is 3,300 GPU-hours. Estimate the cost and wall time from the smoke test before selecting a full training schedule.

## Checklist

### 1. Set up encoder-only initialization

- [ ] Inspect the 900-query FUTR3D checkpoint keys. Use the camera backbone and FPN, plus the LiDAR voxel feature encoder, sparse middle encoder, SECOND backbone, and FPN as the sensor feature extractors. Include their parameters and buffers where present. Record the exact prefixes and source checkpoint hash.
- [ ] Add a training config for this protocol and a selective checkpoint-loading path. Reuse compatible weights only for the approved feature extractor modules. Initialize MAFS sampling and fusion, query embeddings, the Transformer decoder, detection head, and AQR with their normal fresh initialization. Start a new optimizer and schedule. Log loaded keys and fail if expected encoder keys are missing or incompatible.
- [ ] Use the verified corrected PERUN training annotations and standard nuScenes validation split. Record the training pickle hash and resolved config. Verify the annotations referenced by the job before training.
- [ ] Use trainable sensor feature extractors for the first run, with their initialization shared across runs. Verify the backbone freeze and normalization settings in the resolved config. Tell the supervisor which sensor necks were included in the pretrained boundary and whether the feature extractors were updated during training.

### 2. Verify and run the paired experiment

- [x] On Beast3, verify that all 876 loaded sensor tensors match the original checkpoint and that the detection stack tensors are identical before and after loading. The paired configs resolve to the same model and differ by exactly the dropout transform in the training pipeline.
- [ ] Confirm the optimizer starts fresh and validation runs on PERUN.
- [ ] After GPU approval, run a short PERUN smoke test. Try the previous global batch of 32, measure peak memory and step time, and confirm finite loss and gradients in the new detection stack, router, and trainable feature extractors. Verify that clean validation starts correctly.
- [ ] Set a common training schedule based on the pilot and budget. Use the same corrected data, encoder weights, fresh-stack initialization seed, hard gating, effective batch size, optimizer, learning-rate schedule, and checkpoint selection rule for both runs.
- [ ] **Run A, hard AQR + dropout.** For each training sample, choose with equal probability between keeping both sensors, zeroing all camera inputs, and zeroing LiDAR.
- [ ] **Run B, hard AQR without dropout.** Train independently using the same initialization protocol and keep both sensor inputs during training. A versus B estimates the effect of training-time sensor dropout with AQR enabled. An AQR-disabled baseline with the same dropout setting is a separate control for the effect of AQR.

### 3. Capture qualitative progress

- [ ] Reuse the repository’s prediction visualization path and router diagnostics. Select a few fixed validation sample tokens spanning several classes, distances, and scene types. Use the same frames, display bounds, confidence threshold, and view at each snapshot.
- [ ] Inspect early and later epoch checkpoints with the separate single-GPU job. At batch 32 an epoch is about 880 optimizer steps. Submit the same frame indices for each checkpoint. The tool writes BEV figures, labeled boxes, confidences, sample tokens, and the checkpoint path. Ground truth comes from the raw nuScenes annotations.
- [ ] Compare early and later snapshots for missed objects, false positives, misclassified objects, and a tendency to predict only common classes. Choose a few clear examples for the meeting.
- [ ] Export route counts and percentages by decoder layer and corruption condition across those same samples. Keep one optional per-query export with sample token, query index, layer, 3D reference point, route probabilities, and selected route. Avoid dumping every query in the training console.
- [ ] Compare clean and corrupted versions of the same frames. Check whether routes shift toward camera after LiDAR drop and toward LiDAR after camera drop. Use the box visualizations and detection metrics to judge whether the changes help.

### 4. Evaluate and prepare for the meeting

- [ ] Evaluate clean, full LiDAR drop, full camera drop, and the `[-60°, 60°]` LiDAR FOV scenario using the same validation tokens, settings, and metric definitions. Report absolute mAP and NDS and the clean-to-corrupted change in percentage points.
- [ ] Record the commit, checkpoint, resolved config, split, corruption, seed, batch size, schedule, and commands. Label smoke-test and in-progress results accordingly.
- [ ] For the meeting, prioritize evidence that encoder-only loading works, a few annotated prediction snapshots, and routing summaries under clean and full sensor drop. Present whichever matched training and validation results have completed by then.

## Likely implementation files

| Location | Role |
|---|---|
| `plugin/futr3d/configs/lidar_cam/` | Encoder-initialized training configs for AQR with and without dropout and the shared schedule. |
| `mmdet3d/apis/train.py` or a small helper it calls | Explicit selective initialization before training, plus a loading report. |
| `plugin/futr3d/models/utils/query_router.py` and `futr3d_attention.py` | Reuse existing diagnostics and expose query context where needed. |
| `tools/verify_mafs_aqr.py` and the existing visualization path in `tools/test.py` | Verify checkpoint loading and produce fixed-frame routing and detection snapshots. Add a small inspection utility if needed. |
| PERUN `.sbatch` scripts | Launch the smoke test and paired trainings with explicit data and output paths. |

## PERUN commands

Run from the PERUN checkout on `mafs-aqr-scratch` after pushing the code. Point
`train_info` at the verified corrected training pickle from the earlier run.

```bash
train_info=work_dirs/perun_aqr_drop_b32_corrected_6e_seed0_187312/nuscenes_infos_train_corrected.pkl
test -s "$train_info"

sbatch --job-name=aqr-enc-smoke --time=00:20:00 \
  tools/perun-aqr-encoder-init.sbatch drop "$train_info" 12 2
```

Look for finite training losses and check GPU memory during the smoke test. The
20-minute allocation may end before the first epoch checkpoint. After the
smoke test, use the same epoch count and samples per GPU for both full runs.
The provisional schedule is 12 epochs with clean validation and checkpoints
every epoch. The batch-32 test ran out of CUDA memory on backward with
trainable encoders. The commands below use batch 16. Each run records the
input hashes. Record the source commit separately from Beast3.

```bash
sbatch --job-name=aqr-enc-review --time=02:00:00 \
  tools/perun-aqr-encoder-init.sbatch drop "$train_info" 12 2 review

# Substitute the job ID from the review submission.
run=work_dirs/aqr-enc-review_b16_12e_seed0_REVIEW_JOB_ID
sbatch tools/perun-aqr-inspect.sbatch "$run/epoch_1.pth"

# After reviewing epoch one, continue through epoch 12.
sbatch --job-name=aqr-enc-drop \
  tools/perun-aqr-encoder-init.sbatch drop "$train_info" 12 2 resume "$run/epoch_1.pth"

sbatch --job-name=aqr-enc-no-drop \
  tools/perun-aqr-encoder-init.sbatch no-drop "$train_info" 12 2
```

Review mode exits after the first checkpoint and validation while keeping the
full cosine schedule for epoch one. Resume mode restores model and optimizer
state and uses a new output directory. It continues without another review stop.

Slurm logs are named `slurm-<job-name>-<job-id>.out`. Each inspection job writes
`work_dirs/aqr_inspect_<job-id>/` with BEV figures, box JSON, and the
`route_summary.csv` and `queries.csv` files.
