# METRA Quadruped baseline

The official METRA checkout is in `../METRA` at commit `e08e76290ca7db7ecd0b4a0752383a17a7a536e4`. The launcher runs the upstream pixel-based DeepMind Control Quadruped environment with three stacked frames, four continuous skill dimensions, and METRA's intrinsic reward. [Official METRA repository](https://github.com/seohongpark/METRA#examples)

## Run

From the Project Idea folder:

```powershell
& '.\metra-baseline\run-quadruped.ps1'
```

The CPU profile uses seed 0 and 12 epochs, with four 100-step rollouts and six 32-transition optimization batches per epoch. The hidden width is 256. The launcher writes a console log here and the upstream training artifacts under `../METRA/exp/QuadrupedBaseline/`. This budget is for verifying the training pipeline.

## Verified run

`../METRA/exp/QuadrupedBaseline/sd000_1795902238_dmc_quadruped_metra/` contains the successful run. It completed 4,800 training transitions and wrote three evaluations of eight trajectories each, at 0, 1,600, and 3,200 training transitions.

- `progress.csv` contains all 12 training epochs, including the policy, critic, and trajectory-encoder loss and gradient metrics.
- `progress_eval.csv` and `plots/` contain the evaluations.
- `option_policy8.pt` and `traj_encoder8.pt` are the latest periodic snapshots from this run.

## Rebuild the Windows environment

`windows.patch` records the local launcher and worker compatibility changes. The existing checkout already has the patch applied. To apply it to a clean checkout at the commit above, run `git -C METRA apply ../metra-baseline/windows.patch` from Project Idea.

```powershell
$work = Join-Path $PWD 'metra-baseline\.work'
$env:UV_CACHE_DIR = Join-Path $work 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $work 'python'
$env:UV_PYTHON_BIN_DIR = Join-Path $work 'bin'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:TEMP = Join-Path $work 'tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
uv python install 3.8.20 --no-bin
uv venv (Join-Path $work 'venv') --python 3.8.20
$python = Join-Path $work 'venv\Scripts\python.exe'
uv pip install --python $python --index-url https://download.pytorch.org/whl/cpu torch==2.0.1
uv pip install --python $python -r .\metra-baseline\requirements-windows.txt
uv pip install --python $python --no-deps dm-control==1.0.5
```

The Windows setup uses MuJoCo 2.2.2 and GLFW. The DMC Quadruped run uses the official Python packages and the bundled Garage source.
