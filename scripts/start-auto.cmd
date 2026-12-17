@echo off
setlocal
cd /d "%~dp0"
if exist "irodori-monitor.exe" (
  irodori-monitor.exe --launch -- --backend auto %*
) else (
  cd ..
  target\release\irodori-monitor.exe --launch -- --backend auto %*
)
if errorlevel 1 pause
