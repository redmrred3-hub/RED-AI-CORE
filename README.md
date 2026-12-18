# RED AI CORE — Stage 1

Private central repository for RED AI. Stage 1 is an image-to-3D workflow designed for a Kaggle GPU notebook.

## What is in this first build

- Gradio browser interface with image upload and 3D preview.
- Hunyuan3D-2.1 image-to-shape backend.
- GLB export into the Kaggle working directory.
- Runtime diagnostics for Python, PyTorch, CUDA, GPU memory and expected dataset files.
- Lazy model loading: opening the app and refreshing diagnostics does not load the large model.
- Setup downloads Hunyuan source code only. It does not download model weights.

## Current scope limits

- The supplied Hunyuan3D-2.1 shape checkpoint is image-conditioned. Text-to-3D is not implemented in this build.
- Texture generation is not included. It needs the separate paint model and additional GPU memory.
- This is the first source-code build. It has **not yet been run inside your Kaggle session**, so the first Kaggle test is still required before calling Stage 1 verified.
- The existing extensionless `RED-AI-CORE` starter notebook has been left unchanged.

## Kaggle setup

1. Open the Kaggle notebook that has the Hunyuan3D dataset attached.
2. Enable a GPU accelerator.
3. Pull/clone this private repository into `/kaggle/working/RED_AI_CORE`. Kaggle must have read access to the private repo. If you use a token, store it in Kaggle Secrets, never in notebook code or chat.
4. In a notebook cell, run:

```python
%cd /kaggle/working/RED_AI_CORE
!pip install -r requirements-kaggle.txt
!python scripts/kaggle_setup.py
!python -m red_ai.diagnostics
!python browser/app.py
```

The setup script clones the official Hunyuan3D-2.1 source repository into `third_party/` if it is not already present. It does not install the full upstream requirements or compile optional custom CUDA extensions; this is deliberate so it does not silently replace Kaggle's CUDA-enabled PyTorch. If the backend reports a missing Python package, we will install only the missing compatible dependency based on the Kaggle error.

The app prints a Gradio share URL. Open that URL to use RED AI.

## Expected dataset layout

Configured dataset root:

`/kaggle/input/datasets/volo000/red-ai-hunyuan3d-2-1-models/Hunyuan3D-2.1`

Expected shape files:

- `hunyuan3d-dit-v2-1/model.fp16.ckpt`
- `hunyuan3d-dit-v2-1/config.yaml`

If Kaggle mounts the dataset elsewhere, set `RED_AI_HUNYUAN_DATASET` before starting the app. The code only checks the two expected file paths; it does not scan or modify `/kaggle/input`.

## Output

- Models: `/kaggle/working/RED_AI_CORE/output`
- Logs: `/kaggle/working/RED_AI_CORE/logs`

Kaggle working files are temporary until saved as a Kaggle notebook version or copied to persistent storage.

## Next milestones

1. Run diagnostics without loading model weights.
2. Test one image-to-3D generation and inspect the GLB preview.
3. Fix any runtime/API mismatches found by the actual Kaggle test.
4. Only after Stage 1 is stable, add text-to-3D, texture generation and later Blender control.

## Preservation rules

- Never modify the attached dataset in `/kaggle/input`.
- Do not load large weights during Core initialization.
- Keep credentials out of Git history.
- Kaggle notebook versions and project-file backups are separate recovery mechanisms.
