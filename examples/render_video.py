"""Render a small MP4 in the Kaggle job and make it available for download."""

import shutil
import subprocess
from pathlib import Path


def render(output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError as error:
            raise RuntimeError("The Kaggle environment needs FFmpeg or imageio-ffmpeg.") from error
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24",
            "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ],
        check=True,
    )
    print(f"Saved {output} ({output.stat().st_size} bytes).", flush=True)


if __name__ == "__main__":
    render(Path("/kaggle/working/video.mp4"))
