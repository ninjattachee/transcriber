import argparse
import os
import sys

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe an audio file.")
    parser.add_argument("audio_path", help="Path to the audio file to transcribe.")
    parser.add_argument(
        "--language",
        default="en",
        help="Language code for transcription (default: en).",
    )
    parser.add_argument(
        "--output",
        help="Path to the output subtitle file (default: <audio>.srt).",
    )
    parser.add_argument(
        "--model",
        default="openai/whisper-large-v3",
        help="Hugging Face model id (default: openai/whisper-large-v3).",
    )
    return parser.parse_args()


def format_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    millis = int(round(seconds * 1000))
    hours = millis // 3_600_000
    millis %= 3_600_000
    minutes = millis // 60_000
    millis %= 60_000
    secs = millis // 1000
    millis %= 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def resolve_output_path(audio_path: str, output_path: str | None) -> str:
    if output_path:
        return os.path.expanduser(output_path)
    base, _ = os.path.splitext(audio_path)
    return f"{base}.srt"


def write_srt(output_path: str, chunks: list[dict], fallback_text: str) -> None:
    lines: list[str] = []
    if not chunks:
        lines.append("1")
        lines.append("00:00:00,000 --> 00:00:00,000")
        lines.append(fallback_text.strip())
        lines.append("")
    else:
        for index, chunk in enumerate(chunks, start=1):
            start, end = chunk.get("timestamp", (None, None))
            if start is None or end is None:
                continue
            text = (chunk.get("text") or "").strip()
            if not text:
                continue
            lines.append(str(index))
            lines.append(
                f"{format_timestamp(start)} --> {format_timestamp(end)}"
            )
            lines.append(text)
            lines.append("")

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def main() -> int:
    args = parse_args()
    audio_path = os.path.expanduser(args.audio_path)

    if not os.path.exists(audio_path):
        print(f"Audio file not found: {audio_path}", file=sys.stderr)
        return 2

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        args.model, dtype=dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(args.model)

    model.generation_config.suppress_tokens = None
    model.generation_config.begin_suppress_tokens = None

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=dtype,
        device=device,
    )

    result = pipe(
        audio_path,
        return_timestamps=True,
        generate_kwargs={
            "task": "transcribe",
            "language": args.language,
        },
    )
    output_path = resolve_output_path(audio_path, args.output)
    write_srt(output_path, result.get("chunks", []), result.get("text", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
