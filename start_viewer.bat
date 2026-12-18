@echo off
setlocal
cd /d "%~dp0"
set "CLIP=%~1"
if "%CLIP%"=="" (
    if exist "build\metrica_60s\match.json" (
        set "CLIP=build\metrica_60s"
    ) else (
        set "CLIP=build\demo"
    )
)
echo Starte Pitch Replay Viewer fuer: %CLIP%
".\.venv\Scripts\pitch-replay.exe" view "%CLIP%" --control --lines --labels speed
