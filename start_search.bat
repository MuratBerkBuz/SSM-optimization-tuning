@echo off
REM Starts the tibia and femur parameter searches in two separate windows.
REM They run independently of Claude / any IDE. Closing a window stops that search.
REM Re-running this file continues the same studies (finished trials are kept).
REM Usage: double-click, or  start_search.bat [hours]   (default 12)

set HOURS=%1
if "%HOURS%"=="" set HOURS=12
set PY=C:\Users\Murat Berk\.conda\envs\shapeworks\python.exe
cd /d "%~dp0"

for %%B in (tibia femur) do (
    start "SSM search %%B" powershell -NoExit -ExecutionPolicy Bypass -Command ^
      "$env:PYTHONUNBUFFERED='1'; & '%PY%' run_param_search.py --config configs/%%B.json --timeout-hours %HOURS% 2>&1 | ForEach-Object { $l = \"$_\"; $l; Add-Content -Path runs/%%B_search.log -Value $l -Encoding UTF8 }"
)
echo Started tibia and femur searches for %HOURS% hours. Logs: runs\tibia_search.log, runs\femur_search.log
