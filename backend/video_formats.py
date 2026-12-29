from __future__ import annotations

import os
import shutil
import subprocess
import uuid
from pathlib import Path


class VideoConversionError(RuntimeError):
    pass


def transcode_to_browser_mp4(source: Path, destination: Path) -> None:
    ffmpeg_name = os.environ.get("FFMPEG_BIN", "ffmpeg")
    ffmpeg = shutil.which(ffmpeg_name)
    if ffmpeg is None:
        raise FileNotFoundError(
            f"FFmpeg executable '{ffmpeg_name}' was not found. Install FFmpeg or set FFMPEG_BIN."
        )

    temp_output = destination.with_name(
        f"{destination.stem}.{uuid.uuid4().hex}.tmp.mp4"
    )
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-ac",
                "2",
                str(temp_output),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.strip()[-2000:]
            raise VideoConversionError(detail or "FFmpeg could not decode this video.")
        if not temp_output.is_file() or temp_output.stat().st_size == 0:
            raise VideoConversionError("FFmpeg did not create a playable MP4.")
        temp_output.replace(destination)
    finally:
        temp_output.unlink(missing_ok=True)
