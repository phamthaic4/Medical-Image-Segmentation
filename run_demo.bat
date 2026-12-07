@echo off
REM Chay demo local (backend + web). Nhan doi chuot hoac: run_demo.bat [-Dev] [-SkipBuild]
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_demo.ps1" %*
