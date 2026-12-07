@echo off
REM Stage B: re-runs the best stage-A trials of tibia and femur at more particles
REM (top_n and particles are set in configs\*.json -> "stage_b"), in two separate windows.
REM Run this after start_search.bat has finished. Finished stage-B trials are skipped on re-run.

set PY=C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe
cd /d "%~dp0"

for %%B in (tibia femur) do (
    start "SSM stage B %%B" powershell -NoExit -ExecutionPolicy Bypass -Command ^
      "$env:PYTHONUNBUFFERED='1'; & '%PY%' run_param_search.py --config configs/%%B.json --stage B 2>&1 | ForEach-Object { $l = \"$_\"; $l; Add-Content -Path runs/%%B_stageB.log -Value $l -Encoding UTF8 }"
)
echo Started stage B for tibia and femur. Logs: runs\tibia_stageB.log, runs\femur_stageB.log
