from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from video_formats import VideoConversionError, transcode_to_browser_mp4

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and ffprobe are required")
class VideoFormatTests(unittest.TestCase):
    def test_mkv_avi_and_mp4_are_normalized_to_h264_mp4(self) -> None:
        assert FFMPEG is not None
        assert FFPROBE is not None
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            for extension, codec in (
                (".mkv", "ffv1"),
                (".avi", "mpeg4"),
                (".mp4", "libx264"),
            ):
                with self.subTest(extension=extension):
                    source = directory / f"source{extension}"
                    destination = directory / f"normalized{extension}.mp4"
                    subprocess.run(
                        [
                            FFMPEG,
                            "-hide_banner",
                            "-loglevel",
                            "error",
                            "-f",
                            "lavfi",
                            "-i",
                            "color=c=blue:s=64x48:r=5:d=0.4",
                            "-an",
                            "-c:v",
                            codec,
                            str(source),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )

                    transcode_to_browser_mp4(source, destination)
                    probe = subprocess.run(
                        [
                            FFPROBE,
                            "-v",
                            "error",
                            "-select_streams",
                            "v:0",
                            "-show_entries",
                            "stream=codec_name",
                            "-of",
                            "default=noprint_wrappers=1:nokey=1",
                            str(destination),
                        ],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(probe.stdout.strip(), "h264")

    def test_rejects_non_video_input_without_leaving_partial_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "not-a-video.mkv"
            destination = Path(temp_dir) / "preview.mp4"
            source.write_text("not a video", encoding="utf-8")

            with self.assertRaises(VideoConversionError):
                transcode_to_browser_mp4(source, destination)

            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
