import argparse
from inference.transcriber import Transcriber


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="guitar-transcribe",
        description="Transcribe guitar audio to MIDI and sheet music.",
    )
    parser.add_argument("audio", help="Path to input audio file (WAV, MP3, FLAC)")
    parser.add_argument("-o", "--output-dir", default="output", help="Output directory")
    parser.add_argument(
        "--formats",
        nargs="+",
        default=["midi", "musicxml"],
        choices=["midi", "musicxml", "pdf"],
        help="Output formats (default: midi musicxml)",
    )
    parser.add_argument("--model", default="basic_pitch", help="Model registry key")
    args = parser.parse_args()

    t = Transcriber(model=args.model)
    result = t.run(args.audio, args.output_dir, args.formats)

    if result.midi_path:
        print(f"MIDI:     {result.midi_path}")
    if result.musicxml_path:
        print(f"MusicXML: {result.musicxml_path}")
    if result.pdf_path:
        print(f"PDF:      {result.pdf_path}")


if __name__ == "__main__":
    main()
