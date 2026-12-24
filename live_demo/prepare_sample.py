"""Prepare an optional, muted example from a local GRID movie."""

import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path)
    args = parser.parse_args()
    dest = Path(__file__).resolve().parents[1] / "output/live-assets"
    dest.mkdir(parents=True, exist_ok=True)
    base = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(args.movie),
        "-an",
    ]
    subprocess.run(
        base
        + [
            "-vf",
            "tpad=start_mode=clone:start_duration=1.2:stop_mode=clone:stop_duration=1,setsar=1",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "14",
            "-movflags",
            "+faststart",
            str(dest / "sample.mp4"),
        ],
        check=True,
    )
    subprocess.run(base + ["-frames:v", "1", str(dest / "poster.jpg")], check=True)


if __name__ == "__main__":
    main()
