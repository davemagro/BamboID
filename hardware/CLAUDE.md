# BamboID — Bamboo Species Identification System

Portable field device built on Raspberry Pi CM5 with Camera Module v3 and a portrait touchscreen. Captures images of bamboo samples and identifies the species using a Prototypical Network (few-shot learning).

## Hardware

| Component | Detail |
|-----------|--------|
| SBC | Raspberry Pi Compute Module 5 |
| Camera | Camera Module v3 (imx708 sensor), MIPI port 2 |
| Display | MIPI port 1 (portrait orientation) |
| OS | Raspberry Pi OS (Bookworm) |

SSH: `rpi@<ip>` password `12121212`

## Project Structure

```
hardware/
  bamboo_app.py           ← main entry point (BamboID app)
  camera_app.py           ← original generic camera app (do not modify)
  bamboo/
    database.py           ← SQLite data layer (BambooDatabase)
    model.py              ← DinoLinearProbeModel (DINO ViT-S/16 + LP, aliased as ProtoNetModel)
    screens/
      home.py             ← Identify screen (camera + Identify button)
      result.py           ← Result screen (profile + confidence)
      species_list.py     ← Browse/search species
      register.py         ← Novel species registration form
    widgets/
      species_card.py     ← Reusable 6-field species profile widget
      nav_bar.py          ← 3-tab bottom navigation
  data/
    species/              ← Support images per species (auto-created)
  start_bamboo.sh         ← Launch script (sets DISPLAY=:0)
  start_camera.sh         ← Launch script for the original camera app
  mon.sh                  ← System monitor (CPU temp, voltage, throttle)
```

## Running the App

**On the Raspberry Pi:**
```bash
bash start_bamboo.sh
```

**Dev machine / no camera (skip GL preview):**
```bash
python bamboo_app.py --no-gl
```

## Dependencies

Install on Raspberry Pi:
```bash
sudo apt install -y python3-picamera2 python3-pyqt5 python3-pyqt5.qtopengl python3-numpy
pip install torch torchvision pillow transformers   # in the app venv
```

**Pre-cache DINOv3 weights for offline field use** (run once with internet):
```bash
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov3-vits16-pretrain-lvd1689m'); print('cached')"
```

## App Screens

| Screen | Navigation |
|--------|-----------|
| **Identify** | Default screen — live camera feed, tap "Identify Species" to capture and run model |
| **Species** | Browse and search all registered species; tap a row to view its full profile |
| **Register** | Register a novel species: fill in 6 profile fields, capture ≥ N support images (user-configurable, default 5) |
| **Result** | Shows top match confidence + full species profile; "Register as New Species" button if needed |

## Species Profile Fields

1. Scientific Name
2. Common Name (Philippine / local)
3. Origin & Geographical Distribution
4. Brief Description
5. Known / Common Uses
6. Propagation Methods

## AI Model (`bamboo/model.py`)

**Real model** — DINOv3 ViT-S+/16 (frozen backbone) + per-query Linear Probe.

| Component | Detail |
|-----------|--------|
| Backbone | DINOv3 ViT-S+/16 from `facebook/dinov3-vits16-pretrain-lvd1689m` via HuggingFace |
| Feature dim | 384 (CLS token, L2-normalized) |
| Classifier | Per-query LinearProbe — trained fresh for each `identify()` call |
| LP hypers | 100 steps, Adam lr=0.01, wd=1e-3 (match research Phase 1 Step D) |
| RPi latency | ~158 ms forward + ~50 ms LP fit ≈ 200 ms total per query (at 1.6 GHz cap) |

```python
class DinoLinearProbeModel:          # bamboo_app.py imports as ProtoNetModel (alias)
    def encode(image_path)           → np.ndarray (384,)    # DINOv3 CLS token, unit-norm
    def compute_prototype(paths)     → np.ndarray (n, 384)  # stack of per-image embeddings
    def identify(query_path, protos) → list[(id, conf)]     # LP fit + softmax predict
```

**Registration flow**: `compute_prototype()` stores the full `(n_support × 384)` embedding
matrix (not a mean vector), giving `identify()` proper k-shot training data.

**Offline**: weights cached at `~/.cache/huggingface/` after first run.  Pass
`model_path='/path/to/dinov3_vits16_local'` (a directory saved via `save_pretrained`) to
`DinoLinearProbeModel()` for a fully offline deployment.

**DB migration**: if the DB has stub entries (old 128-dim random vectors), delete
`~/.local/share/bamboid/species.db` and re-register all species.

## Database

SQLite at `~/.local/share/bamboid/species.db`. Schema is auto-created on first run.

Tables: `species`, `species_images`, `prototypes` (numpy embeddings stored as BLOBs).

## Reused from `camera_app.py`

`bamboo_app.py` and all screens import these directly — never copy-pasted:
- `CameraController` — camera init, autofocus, EV, rotation
- `PhotoCaptureWorker` — threaded still capture with preview restore
- `RotateWorker`, `_make_transform()` — rotation helpers

## Key Design Decisions

- **Dependency injection**: `CameraController`, `BambooDatabase`, and `ProtoNetModel` are created once in `MainWindow` and passed to each screen — no global state.
- **Model interface**: all model calls go through `ProtoNetModel` (alias for `DinoLinearProbeModel`); the interface is stable so the backbone can be swapped without touching UI code.
- **Threading**: all I/O (camera capture, model inference, DB writes) runs in `QThread` workers to keep the UI responsive.
- **Portrait layout**: fullscreen on RPi; `--no-gl` flag disables OpenGL preview for dev-machine testing.
