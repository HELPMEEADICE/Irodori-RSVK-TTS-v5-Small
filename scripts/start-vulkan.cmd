@echo off
setlocal
cd /d "%~dp0"
if exist "irodori-monitor.exe" (
  irodori-monitor.exe --launch -- --backend vulkan %*
) else (
  cd ..
  target\release\irodori-monitor.exe --launch -- --backend vulkan %*
)
if errorlevel 1 pause
