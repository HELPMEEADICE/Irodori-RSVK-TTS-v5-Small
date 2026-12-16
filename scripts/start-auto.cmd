@echo off
setlocal
cd /d "%~dp0"
if exist "irodori.exe" (
  irodori.exe serve --backend auto %*
) else (
  cd ..
  target\release\irodori.exe serve --backend auto %*
)
if errorlevel 1 pause
