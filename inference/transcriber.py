from typing import List, Optional
from guitar_transcriber.pipeline import transcribe, TranscriptionResult


class Transcriber:
    def __init__(self, model: str = "basic_pitch"):
        self.model = model

    def run(
        self,
        audio_path: str,
        output_dir: str,
        formats: Optional[List[str]] = None,
    ) -> TranscriptionResult:
        return transcribe(audio_path, output_dir, formats=formats, model=self.model)
