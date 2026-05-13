import pytest
from data.datasets import list_audio_files


def test_lists_wav_files(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"")
    (tmp_path / "b.mp3").write_bytes(b"")
    (tmp_path / "c.txt").write_bytes(b"")
    result = list_audio_files(str(tmp_path))
    names = [r.split("/")[-1] for r in result]
    assert "a.wav" in names
    assert "b.mp3" in names
    assert "c.txt" not in names


def test_returns_sorted(tmp_path):
    (tmp_path / "z.wav").write_bytes(b"")
    (tmp_path / "a.wav").write_bytes(b"")
    result = list_audio_files(str(tmp_path))
    names = [r.split("/")[-1] for r in result]
    assert names == sorted(names)


def test_raises_on_missing_directory():
    with pytest.raises(FileNotFoundError):
        list_audio_files("/nonexistent/directory")
