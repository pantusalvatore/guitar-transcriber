import numpy as np
import pytest  # noqa: F401 — used in pytest.raises
from models.base import ModelBase
from models.registry import get_model, register


class _DummyModel(ModelBase):
    def predict(self, audio: np.ndarray, sr: int):
        return [(69, 0.0, 0.5, 80)]


def test_register_and_get():
    register("_dummy", _DummyModel)
    model = get_model("_dummy")
    assert isinstance(model, _DummyModel)


def test_get_unknown_raises_key_error():
    with pytest.raises(KeyError, match="not registered"):
        get_model("__nonexistent__")


def test_basic_pitch_registered_by_default():
    from models.basic_pitch import BasicPitchModel
    model = get_model("basic_pitch")
    assert isinstance(model, BasicPitchModel)


def test_dummy_predict_returns_note_events():
    register("_dummy2", _DummyModel)
    model = get_model("_dummy2")
    audio = np.zeros(22050, dtype=np.float32)
    result = model.predict(audio, 22050)
    assert result == [(69, 0.0, 0.5, 80)]
