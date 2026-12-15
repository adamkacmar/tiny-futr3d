# AGENTS.md — Tiny-FUTR3D

## Research context

This repository supports a master's thesis on robust multimodal 3D object detection for autonomous driving. The active direction is integrating MoME-inspired Adaptive Query Routing (AQR) into FUTR3D's Modality-Agnostic Feature Sampler (MAFS) for camera–LiDAR fusion and assessing robustness to sensor degradation and failure on nuScenes and nuScenes-R. Earlier reduced LiDAR-only experiments are a separate contribution.

- Repository: https://github.com/adamkacmar/tiny-futr3d
- Intended working branch: `mafs-aqr` (verify the actual checkout).
- **Read `PROJECT_CONTEXT.md` at the start of research, architecture, training or evaluation tasks.** It contains the architecture, experiment history, checkpoints, data layout, environments, supervisor feedback and next steps.
- Treat actual code, resolved configurations, logs and checkpoints as authoritative over historical documentation. Distinguish observed facts from assumptions and proposals.
- Do not claim improved accuracy, robustness, efficiency or novelty without supporting evidence.

## Approval and safety rules

- Before modifying files, explain the proposed modifications briefly and wait for explicit user approval. Never modify files without explicit confirmation. Read-only inspection is permitted.
- Do not commit, push, switch branches, reset, discard user changes or modify remote state without approval. Preserve uncommitted work.
- Do not initiate expensive GPU experiments or submit Slurm jobs without explicit approval. Use minimal resources and avoid GPU allocations for CPU-only tasks.
- Do not install, upgrade or downgrade dependencies without approval. Do not change SSH settings, credentials or cluster configuration without approval.
- Never overwrite datasets, annotations, checkpoints or previous evaluation results. Ask before deleting or moving data; verify copies before any approved cleanup.
- Do not expose credentials or commit datasets, checkpoints, environments, large logs or other sensitive artifacts.

## Repository and environment

- `plugin/futr3d/` — FUTR3D models and custom components.
- `plugin/futr3d/configs/` — model and evaluation configurations.
- `mmdet3d/datasets/nuscenes_dataset.py` — dataset implementation.
- `mmdet3d/datasets/pipelines/loading.py` — sensor loading.
- `mmdet3d/datasets/pipelines/robustness.py` — custom robustness transforms.
- `tools/train.py`, `tools/test.py` — training and evaluation entry points.
- `work_dirs/` — local experiment outputs; availability varies by machine.

Development uses remote Linux (Beast3 via VS Code Remote SSH) and PERUN HPC (Slurm). Conda environments contain legacy/customized PyTorch, MMCV and MMDetection3D dependencies. Inspect the active environment and actual repository paths before running commands. Do not assume compatibility with current upstream releases. Refer to `PROJECT_CONTEXT.md` for machine-specific paths and command examples.

## Start of a new session

1. Read this file and applicable nested AGENTS.md instructions. Read PROJECT_CONTEXT.md for relevant technical history.
2. Check `git status --short --branch`, `git rev-parse HEAD`, and recent commits. Do not alter the checkout.
3. Inspect the actual files, registry definitions, config inheritance and relevant logs before proposing changes. Use read-only commands.
4. Identify conflicts between the documented state and actual code; report them rather than guessing.
5. Propose a minimal plan and obtain approval before modifying files or submitting jobs.

## Implementation guidelines

- Read existing code before making changes; prefer minimal, targeted edits over broad refactoring.
- Preserve baseline behavior, existing architectures and checkpoint compatibility unless an explicitly approved experiment requires changing them.
- Keep baseline, AQR, and sensor-drop variants identifiable and separately configurable.
- Keep evaluation-only corruption changes separate from training configurations. Implement reusable corruption transforms where practical.
- Follow actual nuScenes-R documentation and source for corruption semantics; distinguish camera FOV from LiDAR FOV, frame dropping from feature masking, and training augmentation from evaluation corruption.
- Preserve sample tokens, ground truth, data splits and evaluation protocols.
- Inspect actual routing inputs, output semantics, modality ordering, gradient flow and mask placement. Do not assume native MoME experts and gated FUTR3D fusion are identical.
- Avoid unrelated architecture redesigns, package changes and speculative optimizations.
- Prefer static checks and small authorized smoke tests before long runs. Never claim tests were executed if they were not.

## Evaluation requirements

- Establish clean nuScenes baseline performance. Compare identical validation samples and corruption definitions/severity.
- Keep clean and corrupted evaluation configs separate and use checkpoints compatible with the evaluated architecture. Verify checkpoint loading and active routing.
- Record checkpoint, commit, resolved config, split, corruption settings, seed, effective batch size, training schedule and exact evaluation command. Use unique output directories.
- Report nuScenes mAP and NDS; include TP errors and per-class AP when useful. Preserve the evaluator's metric labels. Distinguish validation from test results.
- Report absolute performance and clean-to-corrupted degradation in percentage points. Do not compare smoke-test subsets directly with full validation.
- For ablations, isolate AQR from training-time sensor dropping and match other settings where feasible. Report uncontrolled differences.
- Where available, record per-route usage by decoder layer and corruption condition. Prefer aggregate logging over per-query output; check for router collapse and absent-modality behavior.
- Do not fabricate missing results or infer an evaluated epoch from checkpoint filenames alone.

## Working style and documentation

- Be concise, direct and technical. Provide executable commands with verified paths or clearly marked placeholders.
- Explain proposed changes before implementation and wait for approval as specified above.
- At the end of each task summarize changed files, verification actually performed, and important remaining issues.
- Use English for technical documentation and code by default; respond in the user's requested language.
- Propose updates to `PROJECT_CONTEXT.md` after significant implementation decisions or completed experiments. Update it only with user approval, retaining provenance and marking uncertain information.
- Keep this AGENTS.md focused on stable instructions; put evolving research status and experiment details in PROJECT_CONTEXT.md.
