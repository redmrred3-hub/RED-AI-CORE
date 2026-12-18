# Compatibility Analysis & Hardware Constraints

## 1. Identified Compatibility Issues in Upstream Hunyuan3D-2.1 (`82920d6`)

1. **Eager `__init__.py` imports in `hy3dshape`**:
   - Importing `Hunyuan3DDiTFlowMatchingPipeline` from `hy3dshape.pipelines` executes `hy3dshape/__init__.py`, which unconditionally imports:
     - `postprocessors.py` (`import pymeshlab`)
     - `preprocessors.py` (`import cv2`)
     - `surface_extractors.py` (`from skimage import measure`)
   - Fix: `requirements-kaggle.txt` includes `pymeshlab`, `opencv-python-headless`, and `scikit-image`, and `core/diagnostics.py` explicitly checks them.

2. **Preserving Kaggle's CUDA PyTorch**:
   - Upstream `Hunyuan3D-2.1/requirements.txt` pins `numpy==1.24.4`, `bpy==4.0`, `deepspeed`, `cupy-cuda12x`, `tb_nightly`, and `basicsr==1.4.2`, which can conflict with Kaggle's preinstalled CUDA PyTorch/Python runtime.
   - Fix: RED AI never runs upstream's `requirements.txt` directly. `requirements-kaggle.txt` leaves `torch`/`torchvision` untouched and uses compatible bounds (`numpy>=1.24.4,<2.3`).

3. **Avoiding Duplicate Model Downloads**:
   - `Hunyuan3DDiTPipeline.from_pretrained` delegates to `smart_load_model`, which falls back to `huggingface_hub.snapshot_download` if paths don't match.
   - Fix: `HunyuanImageTo3DEngine` prefers `Hunyuan3DDiTFlowMatchingPipeline.from_single_file(SHAPE_CHECKPOINT, SHAPE_CONFIG, ...)` directly against `/kaggle/input/datasets/volo000/red-ai-hunyuan3d-2-1-models/Hunyuan3D-2.1/hunyuan3d-dit-v2-1`.

4. **Tesla T4 VRAM Ceiling (14.56 GB) & Staged Execution**:
   - Shape DiT + VAE + DINOv2 conditioner uses ~10–12 GB VRAM.
   - Loading Text-to-Image (`sdxl-turbo`), Shape (`Hunyuan3D-2.1`), and Paint (`Hunyuan3D-Paint`) simultaneously will OOM a T4.
   - Fix: `core/model_manager.py` enforces exclusive GPU slot swapping (`unload_all()` + `torch.cuda.empty_cache()`), enables `enable_model_cpu_offload()` below 16 GB VRAM, and `core/recovery.py` automatically retries OOM failures at `octree_resolution=192, num_chunks=4000`.

5. **Hunyuan3D-Paint Extension & Dataset Requirements**:
   - `hy3dpaint` needs compiled `custom_rasterizer` (CUDA) and `mesh_inpaint_processor` (C++), `RealESRGAN_x4plus.pth`, `facebook/dinov2-giant`, `stabilityai/stable-diffusion-2-1`, and `hunyuan3d-paint-pbr-v2-1` weights (not included in the Kaggle shape-only dataset).
   - Fix: `MaterialTextureEngine` probes all prerequisites truthfully and falls back to UV-aware procedural PBR map baking + `pygltflib` GLB packing when unavailable.

6. **Gradio 5 vs Gradio 6 API Differences**:
   - Gradio 5 expects `theme`/`css` on `gr.Blocks(...)`, whereas Gradio 6 moves them to `demo.launch(...)`.
   - Fix: `browser/app.py` inspects `inspect.signature(gr.Blocks.__init__)` and `inspect.signature(demo.launch)` dynamically.

7. **Blender 5.1 API Modernizations**:
   - Blender 5.1 runs Python 3.13, updates `Principled BSDF` sockets (`Specular IOR Level` instead of `Specular`), replaces legacy `import_scene.obj` with `bpy.ops.wm.obj_import`, and updates FBX shape key normals & EEVEE (`BLENDER_EEVEE_NEXT` / `BLENDER_EEVEE`).
   - Fix: `blender/communication/bridge_server.py` uses compatibility helpers across these APIs.
