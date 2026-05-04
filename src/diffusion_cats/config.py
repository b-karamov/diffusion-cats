import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch


def get_device(prefer_mps: bool = True) -> str:
    """Выбирает устройство для обучения."""
    if prefer_mps and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    """Фиксирует seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(slots=True)
class TrainingConfig:
    """Основные параметры обучения."""

    dataset_name: str = "huggan/few-shot-cat"
    dataset_split: str = "train"
    image_size: int = 64
    train_batch_size: int = 16
    eval_batch_size: int = 16
    num_epochs: int = 250
    learning_rate: float = 1e-4
    lr_warmup_steps: int = 200
    save_image_epochs: int = 25
    save_model_epochs: int = 50
    output_dir: str = "runs/cats_baseline"
    seed: int = 42
    train_timesteps: int = 1000
    beta_schedule: str = "linear"
    block_out_channels: tuple[int, ...] = (64, 128, 256, 256)
    layers_per_block: int = 2
    limit_samples: int | None = None
    max_train_steps: int | None = None
    num_workers: int = 0
    device: str = field(default_factory=get_device)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["block_out_channels"] = list(self.block_out_channels)
        return data

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path


@dataclass(slots=True)
class ExperimentConfig:
    """Параметры экспериментов."""

    sampling_steps: list[int] = field(default_factory=lambda: [50, 100, 200, 500, 1000])
    ddim_steps_for_report: list[int] = field(default_factory=lambda: [100, 200, 500])
    noise_schedules: list[str] = field(default_factory=lambda: ["linear", "squaredcos_cap_v2"])
    conditioning_labels: list[str] = field(default_factory=lambda: ["dark", "tabby_gray", "light_or_orange"])
    guidance_scales: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0])
    benchmark_num_images: int = 16
    fid_num_images: int = 160

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
