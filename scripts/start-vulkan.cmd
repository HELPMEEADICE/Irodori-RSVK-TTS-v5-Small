@echo off
setlocal
cd /d "%~dp0"
if exist "irodori.exe" (
  irodori.exe serve --backend vulkan %*
) else (
  cd ..
  target\release\irodori.exe serve --backend vulkan %*
)
if errorlevel 1 pause
