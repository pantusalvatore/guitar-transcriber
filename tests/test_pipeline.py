import os
from unittest.mock import patch
import pytest
from guitar_transcriber.pipeline import transcribe, TranscriptionResult

_FAKE_EVENTS = [(69, 0.0, 0.5, 80)]
_PATCH = "models.basic_pitch.BasicPitchModel.predict"


def test_pipeline_returns_transcription_result(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["midi"])
    assert isinstance(result, TranscriptionResult)


def test_pipeline_creates_midi_file(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["midi"])
    assert result.midi_path is not None
    assert os.path.exists(result.midi_path)


def test_pipeline_creates_musicxml_file(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["musicxml"])
    assert result.musicxml_path is not None
    assert os.path.exists(result.musicxml_path)


def test_pipeline_midi_path_none_when_not_requested(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["musicxml"])
    assert result.midi_path is None


def test_pipeline_empty_events_no_exception(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=[]):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["midi"])
    assert result.midi_path is not None


def test_pipeline_creates_output_dir(synthetic_wav, tmp_path):
    out = str(tmp_path / "new_subdir")
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        transcribe(str(synthetic_wav), out, formats=["midi"])
    assert os.path.isdir(out)


def test_pipeline_stem_used_as_filename(synthetic_wav, tmp_path):
    with patch(_PATCH, return_value=_FAKE_EVENTS):
        result = transcribe(str(synthetic_wav), str(tmp_path), formats=["midi"])
    assert "test_440hz" in result.midi_path
