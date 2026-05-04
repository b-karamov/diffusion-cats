import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from diffusers import DDIMScheduler, DDPMScheduler
from diffusers.utils import make_image_grid as hf_make_image_grid
from PIL import Image


def tensor_to_pil(images):
    """Переводит batch тензоров в PIL-изображения."""
    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.detach().cpu().permute(0, 2, 3, 1).numpy()
    images = (images * 255).round().astype("uint8")
    return [Image.fromarray(image) for image in images]


def make_image_grid(images, rows: int | None = None, cols: int | None = None):
    """Собирает изображения в сетку."""
    if rows is None and cols is None:
        cols = int(np.sqrt(len(images)))
        rows = int(np.ceil(len(images) / cols))
    elif rows is None:
        rows = int(np.ceil(len(images) / cols))
    elif cols is None:
        cols = int(np.ceil(len(images) / rows))
    return hf_make_image_grid(images, rows=rows, cols=cols)


def _build_scheduler(method: str, train_scheduler, num_steps: int):
    if method == "ddpm":
        scheduler = DDPMScheduler.from_config(train_scheduler.config)
    elif method == "ddim":
        scheduler = DDIMScheduler.from_config(train_scheduler.config)
    else:
        raise ValueError(f"Неизвестный метод: {method}")
    scheduler.set_timesteps(num_steps)
    return scheduler


def sample_images(
    model,
    train_scheduler,
    *,
    method: str,
    num_steps: int,
    num_images: int,
    image_size: int,
    device: str,
    seed: int,
    class_labels: list[int] | None = None,
    guidance_scale: float = 1.0,
    null_class_label: int | None = None,
    eta: float = 0.0,
):
    """Генерирует изображения методом DDPM или DDIM."""
    model.eval()
    scheduler = _build_scheduler(method, train_scheduler, num_steps)
    generator_device = "cpu" if device == "mps" else device
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    sample = torch.randn((num_images, 3, image_size, image_size), generator=generator).to(device)

    labels_tensor = None
    if class_labels is not None:
        labels_tensor = torch.tensor(class_labels, dtype=torch.long, device=device)
        if labels_tensor.numel() == 1:
            labels_tensor = labels_tensor.repeat(num_images)
        if labels_tensor.numel() != num_images:
            raise ValueError("class_labels должен содержать 1 label или num_images labels")

    use_guidance = labels_tensor is not None and guidance_scale != 1.0
    if use_guidance and null_class_label is None:
        raise ValueError("Для guidance_scale нужно передать null_class_label")

    start = time.perf_counter()
    with torch.no_grad():
        for timestep in scheduler.timesteps:
            model_timestep = timestep.to(device) if hasattr(timestep, "to") else timestep
            if labels_tensor is None:
                model_output = model(sample, model_timestep).sample
            elif use_guidance:
                null_labels = torch.full_like(labels_tensor, null_class_label)
                uncond_output = model(sample, model_timestep, class_labels=null_labels).sample
                cond_output = model(sample, model_timestep, class_labels=labels_tensor).sample
                model_output = uncond_output + guidance_scale * (cond_output - uncond_output)
            else:
                model_output = model(sample, model_timestep, class_labels=labels_tensor).sample
            step_kwargs: dict[str, Any] = {"eta": eta} if method == "ddim" else {}
            sample = scheduler.step(model_output, timestep, sample, **step_kwargs).prev_sample

    elapsed = time.perf_counter() - start
    return tensor_to_pil(sample), {
        "method": method,
        "steps": num_steps,
        "num_images": num_images,
        "seconds": elapsed,
        "seconds_per_image": elapsed / num_images,
        "guidance_scale": guidance_scale,
    }


def sample_ddpm(model, train_scheduler, **kwargs):
    """Сэмплинг DDPM."""
    return sample_images(model, train_scheduler, method="ddpm", **kwargs)


def sample_ddim(model, train_scheduler, **kwargs):
    """Сэмплинг DDIM."""
    return sample_images(model, train_scheduler, method="ddim", **kwargs)


def sample_generation_steps(
    model,
    train_scheduler,
    *,
    method: str,
    num_steps: int,
    image_size: int,
    device: str,
    seed: int,
    class_label: int | None = None,
    guidance_scale: float = 1.0,
    null_class_label: int | None = None,
    num_frames: int = 16,
    eta: float = 0.0,
):
    """Возвращает кадры генерации одного изображения."""
    model.eval()
    scheduler = _build_scheduler(method, train_scheduler, num_steps)
    generator_device = "cpu" if device == "mps" else device
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    sample = torch.randn((1, 3, image_size, image_size), generator=generator).to(device)

    labels_tensor = None
    if class_label is not None:
        labels_tensor = torch.tensor([class_label], dtype=torch.long, device=device)

    use_guidance = labels_tensor is not None and guidance_scale != 1.0
    if use_guidance and null_class_label is None:
        raise ValueError("Для guidance_scale нужно передать null_class_label")

    frame_every = max(1, len(scheduler.timesteps) // max(1, num_frames - 1))
    frames = [tensor_to_pil(sample)[0]]

    with torch.no_grad():
        for step_index, timestep in enumerate(scheduler.timesteps):
            model_timestep = timestep.to(device) if hasattr(timestep, "to") else timestep
            if labels_tensor is None:
                model_output = model(sample, model_timestep).sample
            elif use_guidance:
                null_labels = torch.full_like(labels_tensor, null_class_label)
                uncond_output = model(sample, model_timestep, class_labels=null_labels).sample
                cond_output = model(sample, model_timestep, class_labels=labels_tensor).sample
                model_output = uncond_output + guidance_scale * (cond_output - uncond_output)
            else:
                model_output = model(sample, model_timestep, class_labels=labels_tensor).sample
            step_kwargs: dict[str, Any] = {"eta": eta} if method == "ddim" else {}
            sample = scheduler.step(model_output, timestep, sample, **step_kwargs).prev_sample

            is_frame_step = (step_index + 1) % frame_every == 0
            is_last_step = step_index == len(scheduler.timesteps) - 1
            if is_frame_step or is_last_step:
                frames.append(tensor_to_pil(sample)[0])

    return frames[:num_frames]


def save_grid(images, output_path: str | Path, rows: int | None = None, cols: int | None = None):
    """Сохраняет сетку изображений."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    make_image_grid(images, rows=rows, cols=cols).save(path)
    return path


def benchmark_sampler(model, train_scheduler, methods: list[str], steps: list[int], **sample_kwargs):
    """Замеряет скорость сэмплинга."""
    rows = []
    batches = {}
    for method in methods:
        for num_steps in steps:
            images, metrics = sample_images(model, train_scheduler, method=method, num_steps=num_steps, **sample_kwargs)
            rows.append(metrics)
            batches[(method, num_steps)] = images
    return rows, batches
