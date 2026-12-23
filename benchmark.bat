@echo off
rem Double-click to benchmark every candidate model on this computer.
rem -AcceptRestricted downloads the face models with non-commercial or
rem unpublished licences; read docs\model-selection.md before using it.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\benchmark.ps1" -AcceptRestricted %*
pause
