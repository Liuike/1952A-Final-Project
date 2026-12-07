param(
    [ValidateRange(1, 1000000)]
    [int]$Epochs = 12,
    [ValidateRange(0, 2147483647)]
    [int]$Seed = 0
)

$ErrorActionPreference = 'Stop'
$working = Join-Path $PSScriptRoot '.work'
$python = Join-Path $working 'venv\Scripts\python.exe'
$source = Join-Path (Split-Path -Parent $PSScriptRoot) 'METRA'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The repository-local METRA Python environment is missing. See README.md.'
}

$env:TEMP = Join-Path $working 'tmp'
$env:TMP = $env:TEMP
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $working 'matplotlib'
$env:MUJOCO_GL = 'glfw'
$env:PYTHONPATH = "$source;$(Join-Path $source 'garaged\src')"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUNBUFFERED = '1'
$env:WANDB_MODE = 'disabled'
Remove-Item Env:\WANDB_API_KEY -ErrorAction SilentlyContinue
$env:TF_CPP_MIN_LOG_LEVEL = '3'
$env:START_METHOD = 'spawn'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
New-Item -ItemType Directory -Path $env:TEMP, $env:MPLCONFIGDIR -Force | Out-Null

$console = Join-Path $PSScriptRoot ('quadruped-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$flags = @(
    '--run_group', 'QuadrupedBaseline', '--env', 'dmc_quadruped',
    '--algo', 'metra', '--encoder', '1', '--frame_stack', '3',
    '--normalizer_type', 'off', '--discrete', '0', '--dim_option', '4',
    '--use_gpu', '0', '--sample_cpu', '1', '--seed', "$Seed",
    '--n_parallel', '1', '--n_thread', '4', '--n_epochs', "$Epochs",
    '--max_path_length', '100', '--traj_batch_size', '4',
    '--trans_minibatch_size', '32', '--trans_optimization_epochs', '6',
    '--sac_min_buffer_size', '256', '--sac_max_buffer_size', '6000',
    '--model_master_dim', '256', '--n_epochs_per_eval', '4',
    '--n_epochs_per_log', '1', '--n_epochs_per_save', '4',
    '--n_epochs_per_pt_save', '4', '--n_epochs_per_pkl_update', '4',
    '--num_random_trajectories', '8', '--eval_record_video', '0',
    '--eval_plot_axis', '-15', '15', '-15', '15'
)

Push-Location -LiteralPath $source
try {
    & $python -B -u 'tests/main.py' @flags 2>&1 | Tee-Object -FilePath $console
    if ($LASTEXITCODE -ne 0) {
        throw "METRA exited with code $LASTEXITCODE. See $console."
    }
} finally {
    Pop-Location
}
