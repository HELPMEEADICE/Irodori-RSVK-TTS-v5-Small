@echo off
setlocal
cd /d "%~dp0"
if exist "irodori.exe" (
  irodori.exe serve --backend cuda %*
) else (
  cd ..
  target\release\irodori.exe serve --backend cuda %*
)
if errorlevel 1 pause
