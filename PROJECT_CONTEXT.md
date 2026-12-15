# PROJECT_CONTEXT.md — Tiny-FUTR3D thesis handoff

Snapshot: 2026-12-14. Read alongside the root `AGENTS.md`, which governs permissions and working rules. This file records mutable research context for the `tiny-futr3d` repository. It summarizes project conversations, not a live audit of the checkout. The branch URL could not be accessed when this file was prepared. Treat the local code, resolved configs, logs and checkpoints as authoritative; historical notes below may be stale. Do not silently turn hypotheses into established facts.

## 1. Project and research objective

Master's thesis at FIIT STU: multimodal 3D object detection for autonomous driving. The current research direction is improving robustness of FUTR3D camera–LiDAR fusion under degraded or missing sensors by adapting the Adaptive Query Routing (AQR) idea from MoME. The previous contribution was reducing the computational size of LiDAR-only FUTR3D; it is a separate experiment, not necessarily the configuration used for current fusion training.

- Working repository: https://github.com/adamkacmar/tiny-futr3d
- Current intended branch: https://github.com/adamkacmar/tiny-futr3d/tree/mafs-aqr (`mafs-aqr`).
- Upstream FUTR3D: https://github.com/Tsinghua-MARS-Lab/futr3d ; paper https://arxiv.org/abs/2203.10642
- MoME reference implementation: https://github.com/konyul/MoME
- MoME failure configs: https://github.com/konyul/MoME/tree/main/projects/configs/mome/failure_case
- Primary benchmark: nuScenes v1.0-trainval; robustness experiments use nuScenes-R-style corruptions, including FOV masking, camera drop and LiDAR drop.
- Current implementation scope is camera + LiDAR, not radar. Do not broaden the experiment without a reason.
- Research question: can per-object-query routing improve robustness to sensor failures relative to conventional MAFS fusion while retaining useful clean-data accuracy?
- Do not claim novelty or improved robustness before checking prior work and matched experiments.

## 2. First actions in a new session

Run read-only inspection before changing anything. Confirm branch, commit, dirty changes, repository structure, existing instructions, configs and recent changes. Preserve uncommitted user work.

```bash
git status --short --branch
git rev-parse HEAD
git log -10 --oneline
git branch -avv
git remote -v
find . -name AGENTS.md -not -path './.git/*'
find plugin/futr3d -maxdepth 4 -type f | sort
rg -n -i 'adaptive.query|aqr|routing|router|sensor.drop|fusion_mlp|fov60|robustness|mafs' plugin mmdet3d tools
```

If `rg` is unavailable use `grep -RIn`. Inspect actual base-config inheritance, registries, training/evaluation entry points, AQR implementation, decoder and feature sampler, corruption transforms and any local experiment scripts. Identify an appropriate baseline commit before comparing branches; do not assume `main` or `master` is the correct baseline. Inspect logs and resolved configs in `work_dirs` when available. Do not reset, switch branches, delete data, submit jobs or download large datasets without authorization. If no task is specified, report current state and propose the smallest next useful step.

## 3. Architecture: FUTR3D and intended MAFS + AQR adaptation

### Original FUTR3D

Independent modality-specific backbones encode LiDAR and camera inputs. A sparse object query represents a candidate detection and has a 3D reference point. At each decoder layer, MAFS (Modality-Agnostic Feature Sampler) extracts query-aligned evidence:

- LiDAR: project reference point into BEV and use deformable attention with learned offsets and weights to sample BEV features.
- Camera: project the 3D point into calibrated camera views, sample image feature maps and aggregate visible views/scales using query-conditioned weights.
- Fusion: concatenate sampled modality features and apply a fusion MLP. In the full-width camera–LiDAR configuration, the working understanding is 256 + 256 -> 512 -> 256; verify actual tensor dimensions in the active config.
- The fused representation contributes to the query update; positional encoding, residual connections and normalization also matter. Inspect exact order in the code.
- The decoder is historically understood as one Transformer decoder with six layers, not six independent decoders. Each layer has query self-attention, cross-attention (MAFS sampling/fusion), and FFN. Fusion modules are understood to be layer-specific; verify parameter sharing and layer operation order.

### Current adaptation

The intended minimal-change integration preserves FUTR3D feature sampling and introduces an AQR-inspired routing decision between sampled modality features and the fusion MLP. Each query may select LiDAR only, camera only, or both. Conceptually:

```text
LiDAR -> backbone -> BEV features ------\
                                        MAFS -> per-query LiDAR and camera features
Camera -> backbone -> image features --/                    |
                                                             v
Object query + 3D reference point -----------------> adaptive routing
                                                             |
                                     LiDAR only / camera only / both
                                                             |
                                              existing fusion MLP
                                                             |
                                            decoder query update
```

Schematic only: the exact router inputs and the position of mask/weight application must be read from the branch. A conceptual gated fusion expression is `MLP(concat(g_lid * f_lid, g_cam * f_cam))`, with gates corresponding to the three valid modality combinations. This is not a claim about exact implementation or gradient flow. Unlike native MoME, masking inputs to one shared fusion MLP does not automatically constitute three separate expert networks. If both samplers and both backbones run before gating, it also does not automatically save their compute.

MoME AQR + LAM (local attention mechanism) is the research inspiration. Previous comparisons discussed local BEV attention around reference points in MoME versus FUTR3D deformable sampling; both use query-aligned geometric evidence but differ in sampling/fusion and expert selection. Verify original MoME implementation and equations before claiming equivalence. Alternative design considered: replace the fusion block with a more direct MoME AQR/expert module; not confirmed implemented.

### Training-time sensor dropping

MoME-inspired modality dropping was added after the initial routing adaptation. Historical notes mention a 1/3 dropping chance, but whether this refers to three mutually exclusive states, per-modality probabilities, or another mechanism must be checked in source. Determine exact drop granularity (sample/batch/view/query), location in pipeline (raw input, backbone output or sampled features), train/eval behavior, masking semantics, and whether both sensors can be dropped. Never conflate training augmentation with evaluation corruption.

### Implementation audit checklist

- Locate router, MAFS, decoder, head and fusion classes and exact call paths. Trace actual shapes, gate semantics and modality order.
- Verify how router logits/weights are computed, hard vs soft selection, whether straight-through/Gumbel-softmax or other mechanism is used, any routing loss, and whether gradients reach router parameters.
- Check whether routing is per query, decoder layer, batch element or scene; check parameter sharing across layers.
- Check what happens when the preferred modality is absent, whether masks/metadata are propagated, and whether zeros can produce nonzero features via biases/normalization.
- Check reference-point refinement, residuals, dtype/device, AMP compatibility, and state-dict compatibility with baseline checkpoints.
- Validate that the three routes can be exercised, missing-modality behavior is sensible, evaluation deterministic where intended, and default baseline behavior is unchanged.
- Add routing diagnostics only if not already present; avoid per-query console spam and unnecessary GPU synchronization. Aggregate per-route fractions by layer, epoch, and corruption condition. Check distributions and collapse; consider confidence/entropy and class/distance stratification if useful.

## 4. Known code locations (verify existence)

| Path | Historical role |
|---|---|
| `plugin/futr3d/` | Main FUTR3D implementation |
| `plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov.py` | Original full camera–LiDAR config |
| `plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_eval_clean.py` | Clean baseline evaluation |
| `plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_eval_fov60.py` | FOV60 evaluation |
| `plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_aqr.py` | AQR variant |
| `plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_aqr_sensor_drop.py` | AQR + training-time dropping |
| `plugin/futr3d/configs/lidar_only/lidar_0075v_300q.py` | Reduced LiDAR-only config, historical |
| `mmdet3d/datasets/pipelines/robustness.py` | Added robustness transforms |
| `tools/train.py`, `tools/test.py`, `tools/dist_train.sh` | Training/evaluation entry points |
| `work_dirs/` | Experiment configs, logs, checkpoints and TensorBoard files |

Do not invent exact AQR module filenames or class names; discover them locally. Some paths may be absent, renamed, or only present in a different checkout.

## 5. Datasets and robustness protocol

- Full nuScenes v1.0-trainval: 28,130 train samples and 6,019 validation samples. Smoke tests used a subset of 113 samples; do not compare these results against full validation.
- PERUN dataset historical root: `/mnt/project/perun26012560/datasets/nuscenes/` containing `samples`, `sweeps`, `maps`, `v1.0-trainval`, `nuscenes_gt_database`, `nuscenes_dbinfos_train.pkl`, and info PKLs as applicable.
- Repository `data/nuscenes` uses symlinks to data directories and rebuilt `nuscenes_infos_train.pkl` / `nuscenes_infos_val.pkl` with repo-relative paths. Old absolute paths caused errors. FUTR3D converter may add radar information; use compatible metadata, not arbitrary MMDetection3D PKLs.
- Historical path-validation result: 441,792 unique train files and 94,522 unique validation files checked, zero missing (for the then-current data setup).
- nuScenes-R metadata was created at `data/nuscenes-r/nuscenes_infos_val_with_noise.pkl` (6,019 entries). Verify provenance, exact corruption fields, required paths and how each evaluation config consumes it.
- PROJECT -> SCRATCH move was planned/requested; completion and current dataset root are unknown. Check symlinks and filesystem before assuming any migration. Prefer non-destructive copy + verification + relink; never delete source without approval.
- Clean and FOV60 baseline evaluations were reportedly completed in November. Camera drop and LiDAR drop were pending at the last documented status. No actual clean/FOV60 scores are available in this handoff. Check latest results.
- FOV60 is a camera FOV masking experiment; inspect exact angular convention, affected views/regions and mask implementation rather than assuming it. Compare same corruption settings across models.
- MoME camera_drop / lidar_drop configs define failure evaluations; they are not automatically compatible with FUTR3D or plain nuScenes metadata. Check each failure transform and expected dataset fields.

## 6. Experiment history and results

Historical reduced LiDAR-only model changes (verify config): 900 -> 300 object queries; SECOND width 256 -> 128 and layers per stage 5 -> 3; neck 256 -> 128; head 256 -> 128; attention heads 8 -> 4; FFN 1024 -> 512. Parameters 18.58M -> 6.69M (~64% reduction). Do not apply these changes to multimodal configs unless requested.

| Run | NDS | mAP | Status |
|---|---:|---:|---|
| Reduced LiDAR-only, epoch 4, 300 queries | 0.5739 | 0.4702 | Historical reported |
| Reduced LiDAR-only, epoch 10, 300 queries | 0.6680 | 0.6119 | Historical reported |
| AQR + sensor drop, batch 32, 6 epochs, seed 0 | 0.6024 | 0.7013 | Observed log line; epoch/split/metric mapping needs verification |

Reduced LiDAR-only epoch 4 additionally reported mATE 0.3710, mASE 0.2757, mAOE 0.3589, mAVE 0.4125, mAAE 0.1938.

AQR smoke test (113 samples, epoch 1): ~0.276 s/iteration, ~5.0 GB memory, loss ~5.92, grad_norm ~31.5. Reported validation metrics: mATE 0.3448, mASE 0.7081, mAOE 1.5247, mAVE 0.3426, mAAE 0.1720; car AP@0.5 0.7813, pedestrian 0.7365, bicycle 0.2548. Subset metrics are diagnostic only.

Latest explicitly documented long-run directory (Dec 1 conversation): `perun_aqr_drop_b32_6e_seed0_185484` (possibly under `work_dirs/`). Contents:

```text
20261130_161544.log
20261130_161544.log.json
epoch_6.pth
latest.pth
lidar_0075v_cam_vov_aqr_sensor_drop.py
tf_logs/
```

Exact observed line: `pts_bbox_NuScenes/NDS: 0.6024, pts_bbox_NuScenes/mAP: 0.7013`. Preserve labels as logged; NDS below mAP can be valid, but confirm evaluator output, split, epoch and checkpoint before using in thesis. Do not infer this is epoch 6 solely from the presence of `epoch_6.pth`.

Original camera–LiDAR checkpoint historical location: `work_dirs/lidar_0075_cam_vov_900q/lidar_0075_cam_vov_900q.pth`. Verify actual checkpoint architecture before loading. Baseline clean and FOV60 output files used `clean.pkl` and `fov60.pkl` in unique evaluation directories.

## 7. Compute environments

### Beast3 workstation

- 2 x NVIDIA RTX 4090.
- Historical repository path `/home/kacmara/tiny-futr3d` (also `~/tiny-futr3d`).
- Envs `futr3d` (historical), `futr3d-h200-test` (PyTorch 2.1.2+cu121), and separate `mome` environment (torch 1.11.0 cu11.3, mmcv-full 1.6.0, mmdet 2.24.0, mmdet3d 1.0.0rc5, spconv-cu111, flash-attn 0.2.2).
- Do not mix the legacy MoME stack into the FUTR3D environment. FUTR3D upstream is based on MMDetection3D 1.0.0rc6; this fork has compatibility changes. Check actual versions and custom CUDA extensions before changing packages.
- Graphify installation was explored; uv/pipx and sudo/apt were unavailable or unsuitable. Not a prerequisite for model work.

### PERUN HPC

- Slurm, partitions historically `gpu_short`, `gpu_long`, `viz` (L4); H200 training node observed. Verify current partition limits and GPU type.
- Project/QOS: `perun26012560`. Association output historically showed `gres/gpu=32`; do not interpret this as remaining GPU-hours without checking scheduler/accounting.
- Miniconda and environment transferred via conda-pack into `~/envs/futr3d-h200-test`, followed by `conda-unpack`. Torch 2.1.2+cu121 validated; TensorBoard installed. A packed env may not appear in `conda env list`; activate by path or source its activate script.
- Older PyTorch/CUDA stack compatibility with H200 was an issue. Absolute dataset paths and mmcv scatter_gather mismatch were previously fixed; inspect changes rather than reinstalling blindly.
- Historical batch script `perun-aqr.sbatch`: 1 GPU, 8 CPU, 32 GB RAM, 60 min (example, not recommended duration for a full run). Job 173227 ran on gpu21 (H200). Other attempts stalled on gpu16 and failed on gpu18. Recent SSH forwarding error indicated destination reachability issue; no confirmed host diagnosis.
- Keep GPU allocations minimal; avoid allocating GPUs for file operations, log parsing or environment setup. Do not assume a stalled job is healthy. Use real job state, output, resource usage and logs.

```bash
# Activate packed environment on PERUN (verify path)
source ~/envs/futr3d-h200-test/bin/activate
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
# Run CUDA checks on allocated GPU node, not login node.

# Job status and node assignment
squeue -u "$USER" -o '%.18i %.10T %.10M %.10L %R'
scontrol show job -d <jobid>
sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode,AllocTRES
# Find stdout/stderr paths in scontrol output; then tail -f the correct file.

# Short interactive allocation (only when needed)
srun --partition=gpu_short --gres=gpu:1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=00:15:00 --pty bash
# exit to release the allocation; scancel <jobid> if needed and authorized.
```

## 8. Evaluation and reproducibility workflow

Example historical single-GPU clean evaluation, to be run inside a suitable environment/allocation from repo root. Check CLI options and paths before use. For AQR, use an evaluation config preserving AQR architecture; do not load AQR checkpoint into plain baseline config.

```bash
run_dir=$(mktemp -d "$PWD/work_dirs/nuscenes_clean_eval.XXXXXX")
checkpoint="$PWD/work_dirs/lidar_0075_cam_vov_900q/lidar_0075_cam_vov_900q.pth"
python -B tools/test.py \
  plugin/futr3d/configs/lidar_cam/lidar_0075v_cam_vov_eval_clean.py \
  "$checkpoint" --gpu-id 0 --seed 0 --eval bbox \
  --out "$run_dir/clean.pkl" \
  --eval-options "jsonfile_prefix=$run_dir/clean"
```

Create `work_dirs` if absent. For FOV60 use the matching FOV60 config and unique output prefix. Camera-drop and LiDAR-drop config names must be discovered or created explicitly. Never overwrite another run's results.

Filter metrics (not merely highlight):

```bash
grep -E 'pts_bbox_NuScenes/(NDS|mAP):' 20261130_161544.log
# JSON logs: inspect keys, then extract validation rows (epoch, NDS, mAP, etc.).
```

For fair experiments, record git commit + dirty diff, resolved config, checkpoint provenance, dataset version/split and corruption specification, seed, optimizer/schedule, effective batch size and GPU count, epoch and all metrics. Keep clean and corrupted evaluations on the same validation split; avoid val/test comparisons. Report NDS, mAP, mATE/mASE/mAOE/mAVE/mAAE and per-class AP when useful. Report absolute performance and clean-to-corrupted degradation (percentage points), not only relative gains.

## 9. Next research steps (proposed priority, reconcile with latest local state)

1. Audit `mafs-aqr`, recent logs and checkpoint(s); produce an accurate architecture and experiment inventory. Identify whether recent changes supersede the November/December notes.
2. Recover baseline clean and FOV60 scores; evaluate missing baseline camera-drop and LiDAR-drop cases using matching protocol. Validate actual corruption effects, not just config names.
3. Evaluate the AQR + sensor-drop checkpoint on all four conditions; verify checkpoint loading and active routing. If checkpoints exist for AQR without sensor dropping, evaluate those too.
4. Construct controlled ablation: baseline MAFS, MAFS + sensor-drop training, MAFS + AQR, MAFS + AQR + sensor-drop training. Match model width, training schedule/data, seeds, initialization and evaluation protocol where possible. If resources permit, multiple seeds. A proposed matrix, not a statement that all runs exist.
5. Instrument routing usage and verify gradient flow, route collapse and failure behavior; analyze whether routes adapt to sensor quality. Add lightweight tests/smoke runs before long jobs.
6. Investigate larger-than-32 batch size only if useful; compare effective batch size, learning-rate schedule, memory and throughput. Check dataset migration and current GPU budget before launching.
7. Document architecture differences and equations for the supervisor; report results with caveats; investigate alternative routing if AQR does not improve robustness.

| Model / training variant | Clean | FOV60 | Camera drop | LiDAR drop |
|---|---|---|---|---|
| Original FUTR3D | Reportedly done | Reportedly done | Verify/pending | Verify/pending |
| FUTR3D + drop only | Unknown | Unknown | Unknown | Unknown |
| FUTR3D + AQR | Unknown | Unknown | Unknown | Unknown |
| FUTR3D + AQR + drop | Check log | Unknown | Unknown | Unknown |

## 10. Supervisor questions and literature

Supervisor requests from November: explain how AQR differs when applied to FUTR3D versus native MoME; research alternatives; adapt AQR training into FUTR3D. Also clarify whether implementation uses one decoder, explicitly show MAFS in architecture diagrams, and explain sampling equations and exact architectural differences. December follow-ups: send comparison, run on PERUN, add AQR logging, check batch >32, inspect decoder after AQR, move data to SCRATCH.

Relevant work to revisit: FUTR3D, MoME, TransFusion (Spatially Modulated Cross Attention / SMCA), CAFuser, SARFusion, EMOS, MetaBEV, UniBEV, and Resilient Sensor Fusion under Adverse Sensor Failures via Multi-Modal Expert Fusion. Verify paper titles, equations, publication details and reported splits. EMOS/MetaBEV/UniBEV were discussed as alternative robust-fusion mechanisms, not necessarily equivalent query-level routers. Distinguish routing granularity, fusion stage, representations, training objectives and explicit missing-sensor support. Prior comparison noted FUTR3D was absent from one MoME failure comparison table and that some published FUTR3D results are on test rather than validation; verify before quoting. Weekly research monitoring exists separately; not required for coding tasks.

## 11. Working conventions for Codex

- Communicate concisely. Prefer concrete commands, actual file paths and minimal targeted changes. User communicates in English and Slovak; code and technical documentation in English are suitable defaults.
- Preserve the existing legacy OpenMMLab compatibility stack and baseline behavior. Avoid unrelated refactors, framework upgrades, or architecture redesigns.
- For every code change state what changed, what was tested, and any unverified issues. Never imply GPU tests passed unless executed. Use CPU/static checks where possible and a short GPU smoke test when authorized.
- Keep generated datasets, checkpoints, logs, environments, credentials and large artifacts out of Git. Do not expose keys or modify SSH configuration without consent.
- Distinguish observed results, user-reported history, proposed experiments and verified code behavior. Do not fill missing experimental results with guesses.
- Propose updates to this handoff when substantive decisions or experiment outcomes change; record exact commit and log paths. Obtain explicit approval before editing either documentation file. Root AGENTS.md governs permissions.

## 12. Outstanding facts to verify

Current branch commit and dirty state; exact AQR classes, router math and dropout probabilities; training schedule and checkpoint initialization; whether both modality samplers always execute; actual clean/FOV60 metrics and all later experiments; whether baseline-drop-only exists; dataset SCRATCH migration; current PERUN allocation/accounting and working env; thesis evaluation deadline and remaining compute budget. None of these should prevent read-only inspection or preparation of reproducible next steps.

## 13. Original Beast3 layout and earlier robustness implementation

Historical companion repositories and data locations from the previous AGENTS.md (verify on the active machine):

- `~/tiny-futr3d/` — this fork.
- `~/MoME/` — reference implementation.
- `~/lidar-camera-robust-benchmark/` — nuScenes-R benchmark toolkit.
- `~/MoME/data/nuscenes/` — dataset.
- `~/MoME/data/nuscenes-r/` — corruption metadata and masks.
- `mmdet3d/datasets/nuscenes_dataset.py` — dataset implementation.
- `mmdet3d/datasets/pipelines/loading.py` — sensor loading.

Development historically used VS Code Remote SSH on Beast3. The earlier handoff recorded a custom `RobustnessLiDARFOV` transform and changes to the main `lidar_0075v_cam_vov.py` config for the initial [-60°, 60°] LiDAR FOV experiment. Later conversations also refer to camera FOV masking. These are not interchangeable: inspect the actual transform, modality, angle convention and benchmark documentation before assigning any FOV60 result. Keep evaluation-only corruption separate from training configs. Other potential benchmark cases include LiDAR frame/object failures, camera frame failures, occlusion and calibration noise; these are not confirmed implemented or evaluated.

## 14. Maintaining this document

For each approved experiment update, record date, commit, config, checkpoint, split, corruption modality and severity, seed, training settings, exact metrics and log path. Label status as planned, running, completed (verified), or historical/unverified. Preserve prior results and correct discrepancies explicitly. Do not copy private credentials, raw dataset contents or large artifacts into documentation. The root AGENTS.md contains the approval policy and takes precedence over any suggested commands here.
