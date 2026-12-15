"""Split audio files into fixed-length chunks using ffmpeg.

Usage:
    python src/asr/split_audio.py data/output.mp3 data/output.wav
    python src/asr/split_audio.py data/*.mp3 --minutes 4 --out-dir data/chunks
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def split_audio(src: Path, out_dir: Path, chunk_seconds: int) -> list[Path]:
    """Split `src` into chunks of `chunk_seconds`, keeping the same format."""
    dest = out_dir / f"{src.stem}_{src.suffix.lstrip('.')}"
    dest.mkdir(parents=True, exist_ok=True)
    pattern = dest / f"{src.stem}_%03d{src.suffix}"

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-f", "segment",
        "-segment_time", str(chunk_seconds),
        "-reset_timestamps", "1",
        "-map", "0:a",
        "-c", "copy",  # no re-encode: lossless and fast
        str(pattern),
    ]
    subprocess.run(cmd, check=True)
    return sorted(dest.glob(f"{src.stem}_*{src.suffix}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, help="Audio files (.mp3, .wav)")
    parser.add_argument("--minutes", type=float, default=4, help="Chunk length in minutes (default: 4)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output dir (default: <input dir>/chunks)")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")

    chunk_seconds = int(args.minutes * 60)
    for src in args.files:
        if not src.is_file():
            print(f"skip: {src} (not a file)")
            continue
        out_dir = args.out_dir or src.parent / "chunks"
        chunks = split_audio(src, out_dir, chunk_seconds)
        print(f"{src} -> {len(chunks)} chunks in {chunks[0].parent if chunks else out_dir}")


if __name__ == "__main__":
    main()
