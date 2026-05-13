from typing import Any
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


class Trainer:
    def __init__(self, config: dict[str, Any]):
        self.config = config

    def train(self) -> None:
        raise NotImplementedError(
            "Training loop not implemented. "
            "Install guitar-transcriber[training] and implement trainer.py."
        )
