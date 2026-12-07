# DoDont-style Quadruped Run dataset

Eight labeled H.264 MP4s rendered from recorded DeepMind Control Suite Quadruped Run states. Each clip is six seconds at 25 fps and 256 × 256 pixels. Both labels use the same simulator, tracking camera, encoding settings, and 4–10 second source window.

- `clips/do/` contains four sustained running clips from distinct MaskDP expert-split episodes. MaskDP describes its source as a near-expert TD3 checkpoint. These clips average 3.89–4.07 m/s and 0.865–0.886 recorded run reward on a 0–1 scale. [MaskDP release](https://huggingface.co/datasets/fangchenliu/maskdp_data)
- `clips/dont/` contains four distinct ExORL random-policy episodes, rendered from the recorded states. The clips include both overturned movement and slow upright movement. [ExORL release](https://github.com/denisyarats/exorl#datasets)

`manifest.json` gives the binary labels (`1` for Do, `0` for Don’t), source URLs and episode IDs, frame bounds, source and video hashes, and measured motion for each clip.

This is a reconstruction of the paper’s four-plus-four quadruped setup. The original episode selection could not be verified. DoDont used a SAC expert for its positive videos. This set uses the published MaskDP TD3 expert trajectories. [DoDont data curation](https://arxiv.org/html/2406.00324v2#A3.SS1)

## Recreate

From this folder, run the generator using the local environment:

```powershell
.\.work\venv\Scripts\python.exe -B .\recreate.py
```

To rebuild the environment with Python 3.13 and `uv`:

```powershell
New-Item -ItemType Directory -Force .work\tmp | Out-Null
$env:UV_CACHE_DIR = Join-Path $PWD '.work\uv-cache'
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:TEMP = Join-Path $PWD '.work\tmp'
$env:TMP = $env:TEMP
uv venv .work\venv --python 3.13
uv pip install --python .work\venv\Scripts\python.exe -r requirements.txt
uv pip install --python .work\venv\Scripts\python.exe --no-deps dm-control==1.0.34
.\.work\venv\Scripts\python.exe -B .\recreate.py
```

The generator reads the cached source episodes when available. For a fresh download, it fetches the four MaskDP episodes and extracts the four ExORL members via HTTP range requests. Source files and temporary renders stay under `.work/`.

## DoDont instruction scorer

`checkpoints/dodont_scorer.pt` contains a PyTorch scorer trained on all eight binary-labeled clips. It uses all 1,192 adjacent frame pairs, with each pair inheriting its video's Do or Don't label. The implementation follows the paper's binary objective, four convolutional layers, three fully connected layers, shared random shifts, and Adam settings. It uses 84 × 84 RGB input, concatenates each ordered frame pair along the channel dimension, and uses locally selected layer widths. [DoDont instruction network](https://arxiv.org/html/2406.00324v2#S4.SS1) · [Implementation details](https://arxiv.org/html/2406.00324v2#A3.SS2)

Train again from this directory:

```powershell
.\.work\venv\Scripts\python.exe -B .\train_scorer.py
```

For a rebuilt environment, install PyTorch after the dataset dependencies:

```powershell
uv pip install --python .work\venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
```

`load_scorer()` loads the frozen model. Pass two equally shaped `uint8` RGB batches in `N × 3 × H × W` order. The model handles resize and normalization and returns the Do probability for each pair. Frame pairs in this training run are 40 ms apart.

```python
from pathlib import Path

import torch
from train_scorer import decode_frames, load_scorer

frames = decode_frames(Path("clips/do/do_01.mp4"))
scorer = load_scorer()
with torch.inference_mode():
    scores = scorer(frames[:1], frames[1:2])
```

The checkpoint includes the dataset hashes, final-fit scores, and a diagnostic that trained on six clips and evaluated on the other two. The diagnostic measures separation within this reconstruction. Cross-robot evaluation would require footage from other robots.
