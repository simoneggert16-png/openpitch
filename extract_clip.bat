@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
    echo Bitte ziehe eine Fussball-Videodatei ^(.mp4^) per Drag-and-Drop auf diese Datei
    echo oder starte im Terminal: .\extract_clip.bat PFAD_ZUM_VIDEO.mp4
    pause
    exit /b 1
)
set "VIDEO=%~f1"
set "NAME=%~n1"
set "OUTDIR=build\%NAME%"
if not exist "%OUTDIR%" mkdir "%OUTDIR%"

echo [1/3] Spielfeld-Kalibrierung starten ^(Punkte im Diagramm + Video anklicken, Enter zum Bestaetigen, Esc zum Speichern^)...
".\.venv\Scripts\pitch-replay.exe" calibrate "%VIDEO%" -o "%OUTDIR%\calibration.json"
if errorlevel 1 (
    echo Kalibrierung abgebrochen oder fehlgeschlagen.
    pause
    exit /b 1
)

echo [2/3] Spieler, Schiedsrichter und Ball mit RF-DETR + ByteTrack extrahieren...
".\.venv\Scripts\pitch-replay.exe" extract "%VIDEO%" -o "%OUTDIR%\tracking" --calibration "%OUTDIR%\calibration.json"
if errorlevel 1 (
    echo Extraktion fehlgeschlagen.
    pause
    exit /b 1
)

echo [3/3] Interaktives 2D-Replay oeffnen...
".\.venv\Scripts\pitch-replay.exe" view "%OUTDIR%\tracking" --control --lines --labels speed
