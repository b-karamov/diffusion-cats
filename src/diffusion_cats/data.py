from collections import Counter
from dataclasses import dataclass
from typing import Iterable

import pandas as pd
import torch
from datasets import load_dataset
from torchvision import transforms

from diffusion_cats.config import TrainingConfig


@dataclass(slots=True)
class PseudoLabelReport:
    labels: list[int]
    names: list[str]
    counts: dict[str, int]
    strategy: str


def build_preprocess(config: TrainingConfig, train: bool = True):
    """Собирает преобразования изображений."""
    steps = [transforms.Resize((config.image_size, config.image_size))]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps += [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    return transforms.Compose(steps)


def load_cat_dataset(config: TrainingConfig):
    """Загружает датасет с котами."""
    dataset = load_dataset(config.dataset_name, split=config.dataset_split)
    if config.limit_samples is not None:
        dataset = dataset.select(range(min(config.limit_samples, len(dataset))))
    return dataset


def apply_image_transform(dataset, config: TrainingConfig, train: bool = True, label_column: str | None = None):
    """Добавляет преобразование изображений к датасету."""
    preprocess = build_preprocess(config, train=train)

    def transform(examples):
        batch = {"images": [preprocess(image.convert("RGB")) for image in examples["image"]]}
        if label_column is not None and label_column in examples:
            batch["class_labels"] = examples[label_column]
        return batch

    dataset.set_transform(transform)
    return dataset


def make_dataloader(dataset, config: TrainingConfig, shuffle: bool = True):
    """Создаёт DataLoader."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
    )


def add_pseudo_label_column(dataset, report: PseudoLabelReport, column_name: str = "pseudo_label"):
    """Добавляет псевдо-метки в датасет.
    На саомом деле уже не псевдо-метки, а лейблы от OpenAI (поменялась концепция)
    """
    if column_name in dataset.column_names:
        dataset = dataset.remove_columns(column_name)
    return dataset.add_column(column_name, report.labels)


def report_from_reviewed_labels(frame: pd.DataFrame, names: Iterable[str]) -> PseudoLabelReport:
    """Собирает отчёт по проверенной разметке."""
    label_names = list(names)
    labels = frame["final_label_id"].astype(int).tolist()
    counts = Counter(label_names[label] for label in labels)
    return PseudoLabelReport(labels=labels, names=label_names, counts=dict(counts), strategy="openai_reviewed")


def slice_label_report(report: PseudoLabelReport, size: int) -> PseudoLabelReport:
    """Обрезает отчёт под быстрый запуск на части датасета."""
    labels = report.labels[:size]
    counts = Counter(report.names[label] for label in labels)
    return PseudoLabelReport(labels=labels, names=report.names, counts=dict(counts), strategy=report.strategy)
