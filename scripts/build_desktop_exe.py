"""Build the native Windows Desktop Application executable (`OpenPitch.exe`) and custom `.ico` icon."""

from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw


def generate_icon(ico_path: Path) -> None:
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Rounded SofaScore dark slate stadium tile (#171C1F + #46C252 + #7A84FF)
    d.rounded_rectangle([8, 8, 248, 248], radius=54, fill=(23, 28, 31, 255), outline=(70, 194, 82, 255), width=8)
    d.rounded_rectangle([26, 44, 230, 212], radius=14, fill=(32, 59, 39, 255), outline=(235, 242, 245, 220), width=5)

    # Halfway line & centre circle
    d.line([(128, 44), (128, 212)], fill=(235, 242, 245, 210), width=5)
    d.ellipse([90, 90, 166, 166], outline=(235, 242, 245, 220), width=5)
    d.ellipse([122, 122, 134, 134], fill=(255, 255, 255, 255))

    # Penalty boxes
    d.rectangle([26, 84, 62, 172], outline=(235, 242, 245, 200), width=4)
    d.rectangle([194, 84, 230, 172], outline=(235, 242, 245, 200), width=4)

    # Tactical passing network lines + SofaScore home/away glowing player nodes
    d.line([(72, 152), (128, 108), (186, 124)], fill=(122, 132, 255, 235), width=6)
    for cx, cy, col in [
        (72, 152, (70, 194, 82, 255)),
        (128, 108, (250, 204, 21, 255)),
        (186, 124, (122, 132, 255, 255)),
    ]:
        d.ellipse([cx - 13, cy - 13, cx + 13, cy + 13], fill=col, outline=(255, 255, 255, 255), width=3)

    img.save(ico_path, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


CS_SOURCE = r"""
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;

[assembly: AssemblyTitle("OpenPitch Desktop")]
[assembly: AssemblyDescription("OpenPitch — SofaScore & FotMob Pro Football Analytics Studio")]
[assembly: AssemblyProduct("OpenPitch")]
[assembly: AssemblyVersion("1.0.0.0")]

namespace OpenPitchLauncher {
    static class Program {
        [STAThread]
        static void Main(string[] args) {
            string appDir = AppDomain.CurrentDomain.BaseDirectory;
            string python = Path.Combine(appDir, ".venv", "Scripts", "python.exe");
            string pythonw = Path.Combine(appDir, ".venv", "Scripts", "pythonw.exe");
            string exeToRun = File.Exists(python) ? python : pythonw;

            if (!File.Exists(exeToRun)) {
                MessageBox.Show(
                    "OpenPitch Python environment (.venv) was not found in:\n" + appDir +
                    "\n\nRun `uv sync --extra extract` in the project directory first.",
                    "OpenPitch Desktop",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return;
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = exeToRun;
            psi.Arguments = "-m pitch_replay.desktop";
            psi.WorkingDirectory = appDir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;

            try {
                Process p = Process.Start(psi);
                if (p != null) {
                    p.WaitForExit();
                }
            } catch (Exception ex) {
                MessageBox.Show("Failed to start OpenPitch Desktop:\n" + ex.Message, "OpenPitch", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }
}
"""


def build_exe(repo_root: Path) -> Path:
    ico_path = repo_root / "assets" / "openpitch.ico"
    generate_icon(ico_path)
    out_exe = repo_root / "OpenPitch.exe"
    csc = Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe")
    if not csc.is_file():
        raise FileNotFoundError(f"csc.exe not found at {csc}")

    with tempfile.TemporaryDirectory() as tmp:
        cs_file = Path(tmp) / "OpenPitchLauncher.cs"
        cs_file.write_text(CS_SOURCE, encoding="utf-8")
        subprocess.run(
            [
                str(csc),
                "/nologo",
                "/optimize+",
                "/target:winexe",
                f"/out:{out_exe}",
                f"/win32icon:{ico_path}",
                "/reference:System.Windows.Forms.dll",
                str(cs_file),
            ],
            check=True,
        )
    return out_exe


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    exe = build_exe(root)
    print(f"Built native Windows Desktop App: {exe} ({exe.stat().st_size} bytes)")
