from http.server import ThreadingHTTPServer
import json
import threading
from urllib.request import Request, urlopen

from pitch_replay.cli import main
from pitch_replay.extract.pitch_model import landmarks
from pitch_replay.studio import StudioState, _make_handler, build_web_bundle, export_static_report, preview_homography_fit
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import save_clip


def test_build_web_bundle_and_static_html_export(tmp_path):
    clip = synthetic_clip(2.0)
    folder = tmp_path / "demo_match"
    save_clip(clip, folder)
    bundle = build_web_bundle(clip, "demo_match")
    assert bundle["id"] == "demo_match"
    assert len(bundle["frames"]) == clip.meta.n_frames
    assert "analytics" in bundle and "teams" in bundle["analytics"]

    out_html = tmp_path / "report.html"
    assert main(["report", str(folder), "-o", str(out_html), "--title", "Unit Test Report"]) == 0
    html = out_html.read_text(encoding="utf-8")
    assert "window.__EMBEDDED_STUDIO_DATA__" in html
    assert "demo_match" in html


def test_preview_homography_fit_and_studio_http_api(tmp_path):
    table = landmarks(105.0, 68.0)
    # Construct clean synthetic perspective projection of 5 landmarks
    chosen = [
        "centre_spot",
        "halfway_far",
        "halfway_near",
        "left_penalty_area_top_right",
        "right_penalty_area_bottom_left",
    ]
    pts = {name: [960.0 + table[name][0] * 14.0, 540.0 + table[name][1] * 12.0] for name in chosen}
    res = preview_homography_fit(pts, 1920, 1080)
    assert res["valid"] is True
    assert res["n_inliers"] == 5
    assert len(res["projected_lines"]) >= 3

    save_clip(synthetic_clip(1.0), tmp_path / "match_a")
    state = StudioState(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(f"{base_url}/api/clips", timeout=5) as resp:
            clips = json.loads(resp.read().decode("utf-8"))["clips"]
            assert any(c["id"] == "match_a" for c in clips)

        with urlopen(f"{base_url}/api/clips/match_a/bundle", timeout=10) as resp:
            b = json.loads(resp.read().decode("utf-8"))
            assert b["id"] == "match_a"

        req = Request(
            f"{base_url}/api/calibrate/check",
            data=json.dumps({"points": pts, "width": 1920, "height": 1080}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            chk = json.loads(resp.read().decode("utf-8"))
            assert chk["valid"] is True
    finally:
        server.shutdown()
        server.server_close()
