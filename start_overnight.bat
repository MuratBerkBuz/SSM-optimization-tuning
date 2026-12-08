@echo off
REM Runs stage A (for the given hours, default 4.5) and then stage B automatically,
REM for tibia and femur, each bone in its own window. Stage A continues the existing study.
REM Stage B settings (top_n, particles) come from configs\*.json -> "stage_b".
REM Usage: start_overnight.bat [hours_for_stage_A]

set HOURS=%1
if "%HOURS%"=="" set HOURS=4.5
set PY=C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe
cd /d "%~dp0"

for %%B in (tibia femur) do (
    start "SSM stage A+B %%B" powershell -NoExit -ExecutionPolicy Bypass -Command ^
      "$env:PYTHONUNBUFFERED='1'; & '%PY%' run_param_search.py --config configs/%%B.json --stage A --timeout-hours %HOURS% 2>&1 | ForEach-Object { $l = \"$_\"; $l; Add-Content -Path runs/%%B_stageA.log -Value $l -Encoding UTF8 }; & '%PY%' run_param_search.py --config configs/%%B.json --stage B 2>&1 | ForEach-Object { $l = \"$_\"; $l; Add-Content -Path runs/%%B_stageB.log -Value $l -Encoding UTF8 }"
)
echo Started stage A (%HOURS% h) followed by stage B for tibia and femur.
