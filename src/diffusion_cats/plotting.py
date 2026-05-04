from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from diffusion_cats.sampling import make_image_grid


def _save_or_return(fig, output_path: str | Path | None):
    if output_path is None:
        return fig
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    return path


def plot_loss_curve(history, output_path: str | Path | None = None, window: int = 20):
    """Рисует график loss."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(history["step"], history["loss"], alpha=0.35, label="loss")
    if len(history) >= window:
        ax.plot(history["step"], history["loss"].rolling(window).mean(), label=f"среднее ({window})")
    ax.set_title("Loss при обучении DDPM")
    ax.set_xlabel("Шаг")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save_or_return(fig, output_path)


def plot_benchmark_times(results, output_path: str | Path | None = None):
    """Рисует сравнение времени генерации."""
    frame = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method, group in frame.groupby("method"):
        group = group.sort_values("steps")
        ax.plot(group["steps"], group["seconds_per_image"], marker="o", label=method.upper())
    ax.set_title("Скорость генерации DDPM и DDIM")
    ax.set_xlabel("Число шагов")
    ax.set_ylabel("Секунд на изображение")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save_or_return(fig, output_path)


def plot_schedule_comparison(histories: dict[str, object], output_path: str | Path | None = None):
    """Сравнивает расписания шума по loss."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for schedule, history in histories.items():
        if len(history) > 0:
            ax.plot(history["step"], history["loss"].rolling(10, min_periods=1).mean(), label=schedule)
    ax.set_title("Сравнение noise schedule")
    ax.set_xlabel("Шаг")
    ax.set_ylabel("Сглаженный MSE")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save_or_return(fig, output_path)


def show_generation_grid(images, title: str | None = None, output_path: str | Path | None = None):
    """Показывает сетку изображений."""
    grid = make_image_grid(images)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(grid)
    ax.set_axis_off()
    if title:
        ax.set_title(title)
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        grid.save(path)
        return path
    return fig
