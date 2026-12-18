"""Command-line entry point for the viewer half of pitch-replay."""

import argparse
import json
from pathlib import Path
import re
import sys

from kloppy.exceptions import KloppyError

from .export import render_video
from .importers import import_open_data
from .renderer import RenderOptions
from .stats import summary
from .synthetic import synthetic_clip
from .tracking import load_clip, save_clip
from .viewer import run_viewer


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _size(value):
    if not re.fullmatch(r"[1-9]\d*x[1-9]\d*", value):
        raise ValueError("size must be WIDTHxHEIGHT with positive even dimensions")
    width, height = map(int, value.split("x"))
    if width % 2 or height % 2:
        raise ValueError("size must have even dimensions")
    return width, height


def _parser():
    parser = _Parser(prog="pitch-replay", description="Replay football tracking data")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="download open data, or use the offline demo")
    demo.add_argument("--offline", action="store_true")
    demo.add_argument("--no-view", action="store_true")
    demo.add_argument("-o", type=Path, default=Path("build/demo"))
    importer = sub.add_parser("import", help="import open tracking data")
    importer.add_argument("provider", choices=("metrica", "skillcorner"))
    importer.add_argument("--match-id", required=True)
    importer.add_argument("--start", type=float, default=0.0)
    importer.add_argument("--end", type=float, default=60.0)
    importer.add_argument("-o", type=Path, required=True)
    for command in ("view", "stats", "render"):
        p = sub.add_parser(command)
        p.add_argument("folder", type=Path)
        if command in ("view", "render"):
            p.add_argument("--control", action="store_true")
            p.add_argument("--lines", action="store_true")
            p.add_argument("--labels", choices=("id", "speed", "off"), default="id")
            p.add_argument(
                "--no-labels", dest="labels", action="store_const", const="off"
            )
        if command == "render":
            p.add_argument("-o", type=Path, required=True)
            p.add_argument("--size")
            p.add_argument("--side-by-side", action="store_true")
            p.add_argument("--video", type=Path)
            p.add_argument("--start", type=float, default=0.0)
            p.add_argument("--end", type=float)
            p.add_argument("--trails", action="store_true")
            p.add_argument("--shape", action="store_true")
            p.add_argument("--heatmap", choices=("home", "away"))
            p.add_argument("--no-hud", action="store_true")

    for command in ("calibrate", "extract"):
        p = sub.add_parser(command)
        p.add_argument("video", type=Path)
        p.add_argument("-o", type=Path, required=True)
        p.add_argument("--start", type=float, default=0.0)
        p.add_argument("--end", type=float)
        if command == "calibrate":
            p.add_argument("--every", type=float, default=4.0)
        else:
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--calibration", type=Path)
            group.add_argument("--pitch-weights", type=Path)
            p.add_argument(
                "--detector", choices=["rfdetr", "ultralytics"], default="rfdetr"
            )
            p.add_argument("--detector-weights", type=Path)
            p.add_argument("--model-size", default="nano")
            p.add_argument("--resolution", type=int, default=768)
            p.add_argument(
                "--device", choices=["auto", "mps", "cuda", "cpu"], default="auto"
            )
            p.add_argument("--no-cache", action="store_true")
            p.add_argument("--home-attacks", choices=["left", "right"])
            p.add_argument("--video2", type=Path, help="optional second camera video for dual-camera fusion")
            p.add_argument("--calibration2", type=Path, help="calibration JSON for --video2")
            p.add_argument("--offset-s", type=float, help="manual Cam 2 sync offset in seconds (default: auto-sync)")

    analytics_p = sub.add_parser(
        "analytics", help="compute SofaScore / FotMob Pro match & player analytics JSON"
    )
    analytics_p.add_argument("folder", type=Path)
    analytics_p.add_argument("-o", type=Path, help="optional output JSON file")

    fuse_p = sub.add_parser(
        "fuse", help="fuse two calibrated camera tracking folders onto one unified 2D pitch"
    )
    fuse_p.add_argument("cam1", type=Path)
    fuse_p.add_argument("cam2", type=Path)
    fuse_p.add_argument("-o", type=Path, required=True)
    fuse_p.add_argument("--offset-s", type=float, help="manual sync offset (t_cam1 - t_cam2)")
    fuse_p.add_argument("--no-auto-sync", action="store_true")
    fuse_p.add_argument("--match-radius", type=float, default=2.8)

    studio_p = sub.add_parser(
        "studio", help="launch interactive SofaScore/FotMob Match Center & 1-Cam/2-Cam Upload Studio"
    )
    studio_p.add_argument("--dir", type=Path, default=Path("build"))
    studio_p.add_argument("--host", default="127.0.0.1")
    studio_p.add_argument("--port", type=int, default=8765)
    studio_p.add_argument("--no-open", action="store_true")

    report_p = sub.add_parser(
        "report", help="export standalone interactive HTML Match Center report"
    )
    report_p.add_argument("folders", type=Path, nargs="+")
    report_p.add_argument("-o", type=Path, required=True)
    report_p.add_argument("--title", default="OpenPitch Match Center")

    desktop_p = sub.add_parser(
        "desktop", help="launch standalone native OpenPitch Desktop Application window"
    )
    desktop_p.add_argument("--dir", type=Path, default=Path("build"))
    desktop_p.add_argument("--port", type=int, default=0)

    auto_p = sub.add_parser(
        "auto-extract", help="zero-click single-camera extraction for 1-90 min matches (OpenVINO GPU/CPU)"
    )
    auto_p.add_argument("video", type=Path)
    auto_p.add_argument("-o", type=Path, required=True)
    auto_p.add_argument("--start", type=float, default=0.0)
    auto_p.add_argument("--end", type=float)
    auto_p.add_argument("--sample-fps", type=float, default=2.0)
    auto_p.add_argument("--home-name", default="Home")
    auto_p.add_argument("--away-name", default="Away")
    auto_p.add_argument("--home-attacks", choices=["left", "right"])
    auto_p.add_argument("--ov-device", default="AUTO")
    return parser


def _extract_command(args):
    if not args.video.is_file():
        raise ValueError(f"Unreadable video: {args.video}")
    from .extract import require_extract

    require_extract()
    from .extract.video import VideoReader

    # Read the video first so an invalid source has one clear diagnostic.
    with VideoReader(args.video, args.start, args.end) as reader:
        if args.command == "calibrate":
            from .extract.calibrate_ui import _run_calibrate

            _run_calibrate(reader, args.o, args.every)
            return
    fps = reader.info.fps
    from .extract.calibration import load_calibration, KeyframeFlowMapper
    from .extract.auto_pitch import KeypointModelMapper
    from .extract.detect import RFDetrDetector, UltralyticsDetector
    from .extract.pipeline import run_extract, ExtractConfig

    mapper = (
        KeyframeFlowMapper(load_calibration(args.calibration))
        if args.calibration
        else KeypointModelMapper(args.pitch_weights, args.device)
    )
    if isinstance(mapper, KeyframeFlowMapper) and not __import__("math").isclose(
        mapper.calibration.fps, fps, rel_tol=0.001
    ):
        raise ValueError(
            f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
        )
    if args.detector == "ultralytics":
        if args.detector_weights is None:
            raise ValueError("--detector-weights required for ultralytics")
        detector = UltralyticsDetector(args.detector_weights, args.device)
    else:
        detector = RFDetrDetector(
            args.model_size, args.resolution, args.device, weights=args.detector_weights
        )
    cfg = ExtractConfig(
        args.start,
        args.end,
        args.device,
        detector,
        mapper,
        home_attacks=args.home_attacks,
    )

    def progress(stage, i, n):
        print(f"{stage}: {i}/{n}", flush=True)

    if args.no_cache:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="pitch-replay-") as temp:
            cfg.cache_dir = Path(temp)
            clip1 = run_extract(
                args.video,
                (args.o / "cam1_tracking") if args.video2 else args.o,
                cfg,
                progress,
            )
    else:
        clip1 = run_extract(
            args.video,
            (args.o / "cam1_tracking") if args.video2 else args.o,
            cfg,
            progress,
        )

    if args.video2 is not None:
        if not args.video2.is_file():
            raise ValueError(f"Unreadable video2: {args.video2}")
        if args.calibration2 is None and args.pitch_weights is None:
            raise ValueError("--calibration2 (or --pitch-weights) is required when --video2 is set")
        with VideoReader(args.video2, args.start, args.end) as reader2:
            fps2 = reader2.info.fps
        mapper2 = (
            KeyframeFlowMapper(load_calibration(args.calibration2))
            if args.calibration2
            else KeypointModelMapper(args.pitch_weights, args.device)
        )
        if isinstance(mapper2, KeyframeFlowMapper) and not __import__("math").isclose(
            mapper2.calibration.fps, fps2, rel_tol=0.001
        ):
            raise ValueError(
                f"calibration2 fps {mapper2.calibration.fps:g} does not match video2 fps {fps2:g}"
            )
        cfg2 = ExtractConfig(
            args.start,
            args.end,
            args.device,
            detector,
            mapper2,
            home_attacks=None,
        )

        def progress2(stage, i, n):
            print(f"cam2 · {stage}: {i}/{n}", flush=True)

        clip2 = run_extract(args.video2, args.o / "cam2_tracking", cfg2, progress2)
        from .multicam import fuse_clips, save_fused_clip

        fused, rep, extra = fuse_clips(
            clip1,
            clip2,
            offset_s=args.offset_s,
            auto_sync=(args.offset_s is None),
        )
        save_fused_clip(fused, rep, extra, args.o)
        print(
            f"fused dual-camera clip: union coverage {rep.union_coverage_pct:.1f}%, "
            f"offset {rep.offset_s:+.3f}s, cross-cam RMSE {rep.cross_camera_rmse_m} m",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
        if args.command == "demo":
            if args.offline:
                clip = synthetic_clip()
            else:
                try:
                    clip = import_open_data("metrica", 1, end_s=10.0)
                except Exception as exc:
                    print(
                        f"Open data unavailable ({' '.join(str(exc).split())}); using synthetic demo",
                        file=sys.stderr,
                    )
                    clip = synthetic_clip()
            save_clip(clip, args.o)
            if not args.no_view:
                run_viewer(clip)
        elif args.command == "import":
            save_clip(
                import_open_data(args.provider, args.match_id, args.start, args.end),
                args.o,
            )
        elif args.command in ("calibrate", "extract"):
            _extract_command(args)
        elif args.command == "analytics":
            from .analytics import full_analytics

            result = full_analytics(load_clip(args.folder))
            text = json.dumps(result, indent=2, allow_nan=False)
            if args.o is not None:
                args.o.parent.mkdir(parents=True, exist_ok=True)
                args.o.write_text(text + "\n", encoding="utf-8")
            else:
                print(text)
        elif args.command == "fuse":
            from dataclasses import asdict
            from .multicam import fuse_clips, save_fused_clip

            c1, c2 = load_clip(args.cam1), load_clip(args.cam2)
            fused, rep, extra = fuse_clips(
                c1,
                c2,
                offset_s=args.offset_s,
                auto_sync=(not args.no_auto_sync and args.offset_s is None),
                match_radius_m=args.match_radius,
            )
            save_fused_clip(fused, rep, extra, args.o)
            print(json.dumps(asdict(rep), indent=2, allow_nan=False))
        elif args.command == "studio":
            from .studio import run_studio

            run_studio(
                build_dir=args.dir,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
            )
        elif args.command == "report":
            from .studio import export_static_report

            out = export_static_report(args.folders, args.o, title=args.title)
            print(f"Saved interactive Match Center report to {out}")
        elif args.command == "desktop":
            from .desktop import run_desktop_app

            return run_desktop_app(build_dir=args.dir, port=args.port)
        elif args.command == "auto-extract":
            from .extract.long_match import run_auto_long_extract

            def prog(stage, i, n):
                print(f"{stage}: {i}/{n}", flush=True)

            _, diag = run_auto_long_extract(
                video=args.video,
                out_dir=args.o,
                start_s=args.start,
                end_s=args.end,
                sample_fps=args.sample_fps,
                home_name=args.home_name,
                away_name=args.away_name,
                home_attacks=args.home_attacks,
                ov_device=args.ov_device,
                progress=prog,
            )
            print(json.dumps(diag, indent=2))
        else:
            dimensions = (
                _size(args.size or ("3840x1080" if args.side_by_side else "1920x1080"))
                if args.command == "render"
                else None
            )
            clip = load_clip(args.folder)
            if args.command == "view":
                run_viewer(
                    clip,
                    RenderOptions(
                        control=args.control, lines=args.lines, labels=args.labels
                    ),
                )
            elif args.command == "stats":
                result = summary(clip)
                print(json.dumps(result, indent=2, allow_nan=False))
                source = result["attack_directions"]["source"]
                print(
                    "Attack directions: "
                    + (
                        "metadata"
                        if source == "metadata"
                        else "inferred"
                        if source
                        else "unknown"
                    ),
                    file=sys.stderr,
                )
            else:
                opts = RenderOptions(
                    width=dimensions[0],
                    height=dimensions[1],
                    trails=args.trails,
                    shape=args.shape,
                    heatmap=args.heatmap,
                    hud=not args.no_hud,
                    labels=args.labels,
                    control=args.control,
                    lines=args.lines,
                )
                render_video(
                    clip,
                    args.o,
                    opts,
                    args.start,
                    args.end,
                    side_by_side=args.side_by_side,
                    video=args.video,
                )
        return 0
    except (ValueError, OSError, RuntimeError, KloppyError) as exc:
        print(f"pitch-replay: {' '.join(str(exc).split())}", file=sys.stderr)
        return 2
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main())
