# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`core` is the Python AI service of RetinaCare: a FastAPI app that runs a stage-1 multi-label fundus classifier (EfficientNet ensemble via `timm`), then, when DR is detected, a stage-2 five-level DR grader (DenseNet121 via `torchvision`), and returns findings, the grade and Grad-CAM overlays. A separate NestJS server (outside this repo, `server/`) calls it when its `AI_MODE="remote"`; the `/predict` response shape is that server's `AiService` contract, so don't rename or drop fields without coordinating.

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # AI_SERVICE_API_KEY must match AI_SERVICE_API_KEY in server/.env.development

# Run (Swagger at http://127.0.0.1:8000/docs)
.venv/bin/python -m uvicorn main:app --app-dir src --port 8000 --env-file .env

# Call /predict on an image and save the Grad-CAM PNG + JSON to ./image
# (also saves the Stage-2 overlay when there is one)
.venv/bin/python src/gradcam.py photo.jpg            # optional 2nd arg: full | stage1 | stage2
```

There is no test suite, linter config, or build step. Verify changes by running the server and hitting `/health` and `/predict` (send `x-api-key` if `AI_SERVICE_API_KEY` is set).

## Architecture

- `src/main.py` — HTTP layer only: API-key check (`x-api-key`, every route except `/`), upload validation (type, size), maps `InvalidImageError`→422 and `ModelNotLoadedError`→503, and optionally writes each Grad-CAM to `GRAD_CAM_DIR`. Model calls go through `run_in_threadpool`.
- `src/analysis.py` — Stage 1, in `Stage1Model` built by `from_env()`, which also owns the `Stage2Model` (`.stage2`) and calls it from `predict()`.
  - `load()` reads `<MODEL_DIR>/ensemble_config.json` (`arch`, `img_size`, `checkpoint` pattern with `{seed}`, `seeds`, per-class `thresholds`) and loads one model per seed. Load failures are caught and stored in `.error` so the API still starts and `/health` returns 503 with the reason.
  - `predict()`: decode → crop black borders → resize to `img_size` → CLAHE on LAB L channel → ImageNet normalize → 4-way flip TTA per model → mean of sigmoids across TTA and seeds → per-class thresholds. Grad-CAM uses only the first model, targets `D` if detected, else the argmax class. Inference and Grad-CAM run under a lock because Grad-CAM hooks aren't thread-safe.
  - `status` is `DETECTED` when any class passes its threshold, otherwise `SUSPECTED` with the top-3 classes ≥ 0.15.
- `src/stage2.py` — `Stage2Model`: torchvision DenseNet121 with a `Dropout(0.4)+Linear(1024,5)` head, loaded from `STAGE2_MODEL_PATH` (default `src/weights/stage2/densenet121_dr_final.pth`, a dict with `state_dict`, `img_size`, `class_names`). Runs only when `stage1.has_dr`. Preprocessing per the project documentation: crop+pad, resize 384, Ben Graham blur (`addWeighted(4,-4,128)`, sigma `BLUR_SIGMA`), circular mask (`MASK_SCALE`), ImageNet normalize, 4-way flip TTA, softmax. `stage2` in `/predict` is `{model_version, level 0-4, label, confidence, probabilities, referable, grad_cam_png_base64, processing_ms}` or `null`; when DR is found but Stage 2 failed to load, `stage2_error` explains why. A Stage 2 load failure never fails `/health` (it's reported under `stage2`).
- `/predict?mode=` lets the doctor choose what runs (`MODES` in `analysis.py`): `full` (default, the pipeline above), `stage1` (Stage 1 only, `stage2` always null) or `stage2` (DR grade only via `_predict_stage2_only`: `stage1`, `grad_cam_class` and `grad_cam_png_base64` are null, the overlay is in `stage2.grad_cam_png_base64`, and it returns 503 if Stage 2 isn't loaded). Every response has `mode`, and `model_version` names only the models that ran.
- Classes are fixed and ordered: `N D G C A H M O` (`CLASSES`); checkpoint heads must have 8 outputs in that order.

## Things to keep in mind

- Preprocessing, TTA and ensembling deliberately mirror the training notebook (`note/efficientnet-b3-ver-4.ipynb`, cells 6, 7, 9, 10, 11) so results match Kaggle. Changes to `crop_black_borders`, `enhance`, `to_tensor` or `_tta` change the model's numbers. The notebooks only cover B3 @ 384px. The active `ensemble_config.json` points at B5 @ 456px weights (`b5v2_seed{seed}.pth`).
- Stage-1 weights and `ensemble_config.json` live in `src/weights/stage1/` (`MODEL_DIR`). Switching Stage-1 models means editing that `ensemble_config.json` only. Defaults when keys are missing: `efficientnet_b3`, 384px, `b3_seed{seed}.pth`. For B3 there's a fallback to the Kaggle export name `v5_efficientnet_b3_seed{seed}.pth`.
- `BLUR_SIGMA`/`MASK_SCALE` in `stage2.py` are the common APTOS values, not confirmed against the DenseNet training notebook (not in this repo); fix them there if the numbers don't match training.
- `.pth` weights and `image/` are gitignored. Relative `MODEL_DIR`, `STAGE2_MODEL_PATH` and `GRAD_CAM_DIR` resolve against the repo root, not the CWD.
- `DEVICE=auto` picks CUDA or CPU and never picks MPS; set `DEVICE=mps` explicitly on Apple Silicon.
