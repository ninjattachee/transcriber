import argparse
import os
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract the audio track from a video file."
    )
    parser.add_argument("video_path", help="Path to the input video file.")
    parser.add_argument(
        "--output",
        help="Path to the output audio file (default: <video>.wav).",
    )
    parser.add_argument(
        "--format",
        default="wav",
        help="Output audio format/extension (default: wav).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    return parser.parse_args()


def resolve_output_path(video_path: str, output_path: str | None, fmt: str) -> str:
    if output_path:
        return os.path.expanduser(output_path)
    base, _ = os.path.splitext(video_path)
    fmt = fmt.lstrip(".") or "wav"
    return f"{base}.{fmt}"


def run_ffmpeg(video_path: str, output_path: str, overwrite: bool) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le" if output_path.lower().endswith(".wav") else "copy",
        output_path,
    ]
    if overwrite:
        cmd.insert(1, "-y")
    else:
        cmd.insert(1, "-n")
    subprocess.run(cmd, check=True)


def main() -> int:
    args = parse_args()
    video_path = os.path.expanduser(args.video_path)

    if not os.path.exists(video_path):
        print(f"Video file not found: {video_path}", file=sys.stderr)
        return 2

    output_path = resolve_output_path(video_path, args.output, args.format)

    try:
        run_ffmpeg(video_path, output_path, args.overwrite)
    except FileNotFoundError:
        print(
            "ffmpeg is required but was not found on PATH.",
            file=sys.stderr,
        )
        return 3
    except subprocess.CalledProcessError as exc:
        print(f"ffmpeg failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode or 1

    print(f"Wrote audio to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
