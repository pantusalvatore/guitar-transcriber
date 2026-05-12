import pytest
from guitar_transcriber.exceptions import GuitarTranscriberError, TranscriptionError


def test_transcription_error_is_guitar_transcriber_error():
    with pytest.raises(GuitarTranscriberError):
        raise TranscriptionError("boom")


def test_transcription_error_wraps_cause():
    cause = ValueError("original")
    try:
        raise TranscriptionError("wrapped") from cause
    except TranscriptionError as e:
        assert e.__cause__ is cause
