@echo off
setlocal
cd /d "%~dp0"
echo Starte OpenPitch SofaScore/FotMob Match Center Web Studio (http://127.0.0.1:8765)...
".\.venv\Scripts\pitch-replay.exe" studio --dir build --port 8765
