# Facial Material Studio

**Lightweight, lighting-aware facial material authoring in real time.**

A camera-driven virtual makeup and creative face-painting studio built around a dynamic facial mesh, a shared UV texture space and a custom CPU software rasterizer. Developed first as a Python prototype and then ported to a standalone browser application, it combines computer vision, computer graphics and interactive material editing without requiring a dedicated GPU renderer or a compute server.

[**Launch the live demo**](https://lidusnorlax.github.io/real-time-3d-makeup/) · [Author's portfolio](https://lidusnorlax.github.io/)

> Allow camera access to use the live preview. Camera processing and rendering run locally; the browser may download the MediaPipe SDK, model and canonical mesh from external hosts.

<!-- DEMO MEDIA: Upload your actual recordings to the paths below, then uncomment the corresponding lines. GIFs are optional; use short, compressed clips. -->
<!-- ![Dynamic UV mapping](media/uv-mapping.gif) -->
<!-- ![Bidirectional painting](media/face-painting.gif) -->
<!-- ![Material and layer editing](media/material-layers.gif) -->

## Engineering highlights

- **Lightweight CPU rendering.** A custom triangle rasterizer uses barycentric interpolation, depth testing and alpha-aware bilinear texture sampling. Numba accelerates the Python implementation; typed arrays, cached compositing, sparse shading and color-space lookup tables keep the browser implementation lightweight.
- **Lighting-aware makeup.** Rather than simply overlaying flat colors, the renderer estimates relative facial illumination from the camera image and transfers broad shading and local luminance detail to the pigment. Interpolated normals and an approximate Blinn–Phong shader support adjustable roughness, metallic and specular properties.
- **Bidirectional UV authoring.** Users can paint in a canonical UV workspace or directly on the visible face. A screen-space picking buffer maps the brush back to the same texture, allowing strokes to remain attached to the moving facial surface.

## Features

| Area | Capabilities |
| --- | --- |
| Tracking & rendering | MediaPipe facial landmarks; fixed topology (468 vertices, 898 triangles in the canonical asset); depth testing; eye and mouth opening protection; mirrored preview |
| Painting | UV guide; direct face painting; brush size, opacity and hardness; eraser; freeze frame |
| Materials | Per-texel color, roughness, metallic and specular maps; matte/glossy/metallic presets; material sphere; adjustable virtual light |
| Semantic editing | Lip, eye-ring and cheek masks; paired regions; expansion, contraction, feathering and region erasing |
| Layers | Up to 16 layers; visibility, locking, ordering, duplication, opacity and undo/redo |
| Persistence | PNG texture import/export; editable NPZ projects (Python) and FMS projects (Web) |

## Architecture

```mermaid
flowchart TD
    A[Camera frame] --> B[MediaPipe Face Landmarker]
    B --> C[Dynamic facial mesh]
    D[Canonical topology and UV coordinates] --> C
    C --> E[CPU rasterizer and depth test]
    E --> F[Screen-space UV and normal buffers]
    G[UV editor and material layers] --> H[Cached color and material maps]
    H --> I[Alpha-aware texture sampling]
    F --> I
    A --> J[Relative luminance estimation]
    I --> K[Lighting and material shading]
    J --> K
    K --> L[Live compositing]
    F --> M[Direct face picking]
    M --> G
```

The canonical mesh provides stable triangle connectivity and texture coordinates. MediaPipe updates the vertex positions each frame. Screen-space barycentric weights interpolate the corresponding UV coordinates, relative depth and normals. The depth-winning triangle provides both the texture sample used for rendering and the UV location used for direct painting. The UV guide is a display overlay and is not included in exported textures.

## Performance

Representative local measurements at a 640 × 480 camera resolution, with five layers. Web measurements include a full-face texture and different materials; the Python and Web workloads are not a controlled cross-platform benchmark.

| Build | FPS | Tracking | Rendering | Capture |
| --- | ---: | ---: | ---: | ---: |
| Python V10.2, synchronous | 30.0 | 7.98 ms | 10.90 ms | 9.17 ms |
| Web V0.8 | 15.3 | 15.22 ms | 16.79 ms | 7.67 ms |
| Web V0.9 | 19.1 | 14.60 ms | 11.57 ms | 6.87 ms |

The Web V0.9 optimization reduced measured rendering time by about **31%** and increased processed frame rate by about **25%** relative to V0.8. Its measured synchronous work was 33.04 ms/frame, but actual throughput was 19.1 FPS due to the full capture and browser scheduling pipeline. Web rendering includes Canvas work. Python V10.3 and Web V0.9.2 were functionally accepted; the numerical baselines above are from the indicated earlier builds. Results are device-dependent, not end-to-end latency measurements.

## Run the Web edition

Use the [live demo](https://lidusnorlax.github.io/real-time-3d-makeup/) or serve the static files locally:

```bash
git clone https://github.com/LIDuSnorlax/real-time-3d-makeup.git
cd real-time-3d-makeup
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000/`, click **Start camera**, and grant camera permission. Use a modern browser with WebAssembly and camera support. HTTPS or localhost is required for camera access. Python here is only a static file server; no Python inference or rendering runs on the server.

The Web edition loads MediaPipe Tasks Vision 0.10.21 and its Face Landmarker model remotely. It prefers `docs/assets/canonical_face_model.obj` and falls back to the upstream MediaPipe asset. Network access may be needed on startup.

## Run the Python edition

Tested environment: Python 3.11, NumPy 1.26.4, MediaPipe 0.10.21, OpenCV-contrib 4.11.0.86, Numba 0.61.2 and llvmlite 0.44.0. Tkinter must be available in the Python environment.

```bash
conda create -n makeup python=3.11 tk
conda activate makeup
pip install -r requirements.txt
```

From the repository root, ensure the following runtime assets exist:

- `assets/face_mesh.json`: the canonical face mesh with aligned vertex/UV indices.
- `models/face_landmarker.task`: the MediaPipe Face Landmarker model ([official model file](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)).
- The [canonical OBJ](https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/tasks/cc/vision/face_geometry/data/canonical_face_model.obj) is the source geometry for mesh preparation. Use the project's mesh preparation utility if the JSON asset is not already present.

```bash
python tools/uv_makeup_editor.py
```

## Source layout

| Path | Responsibility |
| --- | --- |
| `src/texture_warp.py`, `src/material.py` | Python rasterizer and shading |
| `tools/uv_makeup_editor.py`, `tools/region_fill.py`, `tools/layers.py` | Python studio and editing tools |
| `docs/app.js`, `docs/ui.js` | Browser application, camera loop and interface |
| `docs/rasterizer.js`, `docs/material.js`, `docs/protection.js` | Browser geometry, shading and opening masks |
| `docs/paint.js`, `docs/regions.js`, `docs/layers.js`, `docs/guide.js` | Painting, semantic masks, layer compositing and UV guide |
| `docs/test.mjs`, `docs/benchmark09.mjs` | Synthetic regression and performance checks |

Optional developer checks (Node.js is not required to use the Web app):

```bash
cd docs
node test.mjs
node benchmark09.mjs
```

## Scope and limitations

- Landmark-driven mesh deformation, not a fitted statistical 3D morphable model or metric 3D reconstruction.
- Lighting fusion is relative luminance transfer, not calibrated illumination recovery or intrinsic-image decomposition. Material shading is an artistic approximation, not a physically calibrated cosmetic BRDF.
- Eye and mouth masks protect facial openings; external occluders such as hands, hair and glasses are not explicitly segmented.
- The Web version handles one face and uses a 512 × 512 authoring texture. Performance varies with coverage, device and browser. Desktop interaction is the primary target.
- PNG transfers color and alpha only. Python NPZ and Web FMS projects preserve material layers but are not directly interchangeable.

## Credits and licensing

Face tracking and canonical geometry are provided by [MediaPipe](https://github.com/google-ai-edge/mediapipe). Python uses NumPy, OpenCV and Numba; the Web editor uses vanilla JavaScript and Canvas 2D with the MediaPipe Web SDK. Third-party code, models and assets retain their own license terms. See repository license information, if provided, for the project's own code.

[Contact the author](https://lidusnorlax.github.io/)
