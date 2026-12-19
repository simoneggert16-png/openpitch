# OpenPitch

**Free, local-first, open-source single- & dual-camera football tracking and SofaScore / FotMob-grade tactical match analytics studio.**

Turn broadcast clips, tripod sideline recordings, two-camera setups, or open tracking feeds (Metrica & SkillCorner) into an interactive **2D tactical replay**, **1080p / 4K side-by-side MP4 video**, and a complete **SofaScore / FotMob Match Center** — with **RF-DETR** detection, **ByteTrack** multi-object tracking, planar homography + optical-flow camera propagation, automatic **Dual-Camera fusion**, and 35+ match & player metrics.

- **Interactive Live Demo (100% Synthetic & Open Match Data):** [simoneggert16-png.github.io/openpitch](https://simoneggert16-png.github.io/openpitch/)
- **Source Code:** [github.com/simoneggert16-png/openpitch](https://github.com/simoneggert16-png/openpitch)

![2D Tactical Pitch Replay with Space Control, Defensive Lines and Speed Labels](docs/images/demo.png)

---

## Key Capabilities

### 1. 1:1 SofaScore Match Center, Veo Cam Analysebrett & Native Desktop App (`OpenPitch.exe` / `pitch-replay studio`)
- **Authentic `sofascore.com` Dark UI & Floating Player Drawer:** Pure `#000000` canvas, `#171C1F` borderless `16px` cards, `#272C32` floating right-side **SofaScore Player Drawer** (with smooth Gaussian thermal **Match Heatmap**, centered `0`-axis **Rating Breakdown** impact bars, `[All | Shot | Pass | Carry | Def]` action pitch & 5-axis radar), SofaScore Emerald `#46C252` vs Periwinkle `#7A84FF` comparison bars, smooth Catmull-Rom **Match Momentum** spline, dark `#171C1F` **Lineups** pitch, and `#446C46` **Shotmap**.
- **Veo Cam Tactical Analysebrett & Live 3D Video AI Vision Overlay:** Hardware-clock-locked **60 fps sub-frame interpolated** 2D tactical board alongside live `<video>` overlaid with perspective-projected FIFA pitch markings (`H_p2i`), glowing player foot rings, ball lock reticle, **Magnetic Drag-and-Drop Tactic Simulation**, and **3D-projected Telestrator drawing tools** (pass/press arrows, off-ball run lines, danger zones, defensive chain links with metre spacing, distance ruler, and persistent saved freeze-frame coach notes in `coach_notes.json`).
- **Complete Opponent & Own Team Scouting Dossier + Interactive AI Head Coach:** Switch between **Opponent Scouting** and **Own Team Analysis** (key build-up playmaker/pivot, top 5 pass combinations to cut off, **Pressing Victims** with 1-click video turnover clips, flank/half-space entry DNA, DEF–MID–ATT chain distances & space-in-behind) plus a **4-Phase AI Head Coach Matchplan**, individual player video coaching cards, and an interactive Coach Q&A assistant.
- **1-Click Zero-Calibration SOTA 10-FPS Auto-Analyze (`sota_engine.py` & `long_match.py`):** Automatically calibrates single-camera Veo / press-box / tripod videos (5–90 min) via a clean MIT HRNetV2-W48 57-keypoint broadcast pitch detector (`SV_kp` CC-BY-4.0 weights downloaded on demand), **Global Fixed 3D Tripod Bundle Adjustment**, **10-FPS Exact 3D-PTZ Optical-Flow Pose-Graph Optimization** (with projective deadzone zoom tracking, player-masked FFT phase-correlation whip-pan fallback, and multi-round oriented chalk-line sub-pixel snap -> **0 wireframe flickers, ~1.9 px median line error**), hardware-accelerated OpenVINO FP16 GPU football player/GK/ref + dedicated soccer ball detection, **Camera-Motion-Compensated (CMC) ByteTrack**, tracklet-median CIELAB/HSV kit + yellow-referee classification, zero-drop squad consolidation, and **0.0-px pixel-anchored video foot rings** (`pixel_anchors.npz`).
- **Browser Video Upload (1-Camera or 2-Camera) & Landmark Calibrator:** Drag-and-drop one or two `.mp4` clips and click 4+ pitch landmarks with live projected green pitch wireframe validation.
- **60 fps 2D Tactical Replay + Synchronized Video:** Toggle **AI Off-Screen Ghost Players (`G`)**, **Space Control (`C`)**, **Defensive Lines (`D`)**, **Player Trails (`T`)**, **Convex Team Shape (`S`)**, **Camera FOV Outlines (`V`)**, **Density / xT Heatmaps (`H`)**, and **`km/h` Speed / `Name + Pos` / `Rating` Labels (`L`)**.
- **Standalone Static HTML Match Reports (`pitch-replay report`):** Export any analyzed match or multi-clip collection as a single self-contained `.html` file with zero server required.

### 2. AI Off-Screen 22-Player Estimator, Match Predictions & Dual-Camera Fusion (`tactical_ai.py` & `multicam.py`)
- **Single-Camera Coverage & AI Off-Screen Ghost Reconstruction:** Because a typical broadcast camera shows ~35–55% of the pitch where weak-side defenders and goalkeepers are often hidden, `OpenPitch` separates measured `observed` statistics from an explicit **22-Player Off-Screen State-Space Estimator** (`ghost_frames`, with bidirectional kinematic decay, ball-coupled formation attractors, strict camera-FOV boundary exclusion, and uncertainty radius `sigma_m`).
- **AI Match Forecast, Form/Fatigue & Amateur Coach:** Live Poisson-xG + xT **Win / Draw / Loss Probability** timeline, **Next-5-Minute Goal Threat** & flank vulnerability, rolling work-rate (`m/min`) & **Fatigue Drop %** substitution alerts, and auto-prescribed **Amateur Club Training Drills**.
- **Dual-Camera Fusion (`pitch-replay fuse` / `extract --video2`):**
  - **Automatic Sub-Frame Motion Sync:** Aligns Camera 2 to Camera 1's timeline (`offset_s`) by minimizing cross-camera ball and overlapping-zone player discrepancy when no manual offset is supplied.
  - **Automatic Kit & Side Alignment:** Detects and reconciles swapped `home`/`away` cluster labels between cameras via spatial overlap voting and kit RGB fallback.
  - **Precision-Weighted Overlap Fusion & Midfield Handover:** Fuses dual-view observations via Hungarian assignment weighted by confidence and distance from image edges, while stitching track identities cleanly as players cross from Camera 1 into Camera 2 (achieving up to **99%+ full-pitch 22-player coverage** with two standard tripod cameras).

### 3. SofaScore / FotMob Pro Analytics Engine (`analytics.py`)
Every metric is computed directly from observed 2D trajectories, ball kinematics, and camera footprints:
- **Expected Threat & Danger:** Geometric + defender-cone-pressure **Expected Goals (`xG`)**, **Karun Singh 12×8 Expected Threat (`xT`)** bilinear surface (per pass, carry, player, and 8×12 team heatmap), **Key Passes**, and **SofaScore Attack Momentum** timeline (`[-100, +100]`).
- **Passing & Build-Up:** Completed & intercepted passes, **Pass Accuracy %**, Short / Medium / Long & Forward / Lateral / Backward splits, **Progressive Passes**, **Line-Breaking Passes**, **Through-Balls**, **Switches of Play (≥35 m)**, **Crosses**, **Deep Completions (≤20 m)**, and directed **FotMob Passing Networks**.
- **Carrying & Territory:** **Progressive Carries**, **Final-Third Entries**, **Penalty Box Entries**, **Touches in Box**, **Field Tilt %**, **Ball Pitch Thirds**, and **Attack Flanks (Left / Centre / Right %)**.
- **Pressing, Duels & Tactical Block:** **PPDA** (Passes Allowed Per Defensive Action), high-speed **Pressing Actions**, **1v1 Proximity Duels Won %**, **Interceptions**, **High Recoveries (<40 m)**, **Gegenpressing / Counter-Press Recoveries (<5 s)**, **Defensive Line Height**, **High / Mid / Low Block %**, and **Team Compactness (`m²/player`)**.
- **FIFA EPTS Physical Profile:** **5 FIFA Speed Zones** (`0–7`, `7–14`, `14–19.8`, `19.8–25.2`, `25.2+ km/h`), **High-Intensity Accelerations (`≥2.5 m/s²`) & Decelerations (`≤-2.5 m/s²`)**, work rate (`m/min`), sprint bursts, and peak `km/h`.
- **Algorithmic 3.0–10.0 Player Ratings & Formation Detection:** Multi-pillar SofaScore/FotMob player rating (`6.5` baseline across attacking, progression, defending, athletic work, and turnover penalties), automatic **Tactical Role (`GK`, `CB`, `LB`, `RB`, `CM`, `LM`, `RM`, `LW`, `RW`, `ST`)** and **3-Line Formation (`4-3-3`, `4-4-2`, `4-2-4`, …)** inference, plus automatic **MVP** selection.

---

## Quick Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (Python 3.11+, tested on 3.12), then:

```sh
git clone https://github.com/simoneggert16-png/openpitch.git
cd openpitch
uv sync --python 3.12 --extra dev --extra extract
```

### Launch the Interactive SofaScore / FotMob Match Center Web Studio
```sh
uv run pitch-replay demo --no-view -o build/demo
uv run pitch-replay studio --dir build --port 8765
```
*(On Windows, simply double-click `start_studio.bat` to open the Web Match Center, `start_viewer.bat` for the native Pygame viewer, or drag-and-drop an `.mp4` onto `extract_clip.bat`.)*

---

## CLI Reference

```sh
# 1. Open tracking data (Metrica & SkillCorner)
uv run pitch-replay demo --no-view -o build/demo
uv run pitch-replay import metrica --match-id 1 --start 0 --end 60 -o build/metrica_60s
uv run pitch-replay import skillcorner --match-id 1925299 --start 0 --end 60 -o build/skillcorner_60s

# 2. Extract your own 1-Camera video clip (RF-DETR + ByteTrack)
uv run --extra extract pitch-replay calibrate match_cam1.mp4 -o build/cal1.json
uv run --extra extract pitch-replay extract match_cam1.mp4 -o build/match_1cam --calibration build/cal1.json

# 3. Extract & auto-sync a 2-Camera setup onto one unified 105x68m pitch
uv run --extra extract pitch-replay calibrate left_cam.mp4 -o build/cal_left.json
uv run --extra extract pitch-replay calibrate right_cam.mp4 -o build/cal_right.json
uv run --extra extract pitch-replay extract left_cam.mp4 -o build/match_2cam \
  --calibration build/cal_left.json \
  --video2 right_cam.mp4 --calibration2 build/cal_right.json

# Or fuse two already-extracted single-camera folders directly:
uv run pitch-replay fuse build/cam1_tracking build/cam2_tracking -o build/fused_2cam

# 4. Compute SofaScore / FotMob Pro Analytics JSON & standalone HTML Match Report
uv run pitch-replay analytics build/match_2cam -o build/analytics.json
uv run pitch-replay report build/match_2cam -o build/match_report.html

# 5. Native Pygame 2D viewer & 1080p / 4K Side-by-Side MP4 video export
uv run pitch-replay view build/match_2cam --control --lines --labels speed
uv run --extra extract pitch-replay render build/match_1cam -o build/side_by_side.mp4 --side-by-side --control --labels speed
```

---

## Native Window Controls (`pitch-replay view` & Web Replay)

| Key | Action |
| --- | --- |
| `Space` | Pause / resume |
| `Left` / `Right` | Seek −5 / +5 seconds (native viewer) |
| `L` | Cycle player labels (`speed km/h` / `track ID` / `rating` / `off`) |
| `C` | Toggle nearest-player space control |
| `D` | Toggle defensive lines |
| `T` | Toggle player movement trails |
| `H` | Cycle heatmaps (`off` / `home` / `away` / `xT` in Web Studio) |
| `S` | Toggle team convex shape hulls |
| `V` | Toggle camera FOV footprint outlines (Web Studio, shows `CAM 1` + `CAM 2`) |
| `Click` | Inspect player speeds, 5 FIFA speed zones, pass map & SofaScore rating |

---

## Architecture & Scientific Honesty

- **Strict Visibility & Coverage Contract:** Unobserved / carried positions draw faded and never inflate speed, sprint, hull, or pass statistics. Single-camera clips measure visible tracks **while in view** and explicitly report camera pitch coverage `%`. Combining two calibrated cameras via `multicam.py` expands visible coverage up to the full 105×68 m pitch.
- **Clean Open-Source Licensing (MIT, Zero GPL Python Imports):** Neither the core viewer, Web Studio, nor the RF-DETR extraction pipeline imports any GPL/AGPL Python library. `imageio-ffmpeg` runs FFmpeg as a separate program (external subprocess) for H.264 `.mp4` encoding so GPL boundaries remain clean and no GPL code is linked or redistributed in the Python package; optional user-installed Ultralytics adapters remain strictly opt-in. See [docs/dependencies.md](docs/dependencies.md), [docs/extract.md](docs/extract.md), and [docs/tracking-format.md](docs/tracking-format.md).

---

## Credits & License

MIT Licensed. Built upon the foundational [pitch-replay](https://github.com/Sujar-Henry/pitch-replay) tracking contract, Skia/Pygame renderer, and RF-DETR extraction pipeline by **Sujar Henry**, extended by **Simon Eggert** with Dual-Camera spatial-temporal fusion, the SofaScore / FotMob Pro Analytics Engine, and the interactive Match Center & Browser Calibration Web Studio.
