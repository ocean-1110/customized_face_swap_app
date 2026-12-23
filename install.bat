@echo off
rem Double-click to create the virtual environment and install dependencies.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install.ps1" %*
pause
