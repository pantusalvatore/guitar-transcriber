from typing import Dict, Type
from models.base import ModelBase

_REGISTRY: Dict[str, Type[ModelBase]] = {}


def register(name: str, cls: Type[ModelBase]) -> None:
    _REGISTRY[name] = cls


def get_model(name: str) -> ModelBase:
    if name not in _REGISTRY:
        raise KeyError(f"Model '{name}' not registered. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


# Register default models
from models.basic_pitch import BasicPitchModel  # noqa: E402
register("basic_pitch", BasicPitchModel)
