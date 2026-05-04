import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from diffusers.optimization import get_cosine_schedule_with_warmup
from tqdm.auto import tqdm

from diffusion_cats.config import TrainingConfig, set_seed


def save_checkpoint(output_dir: str | Path, model, scheduler, config: TrainingConfig, name: str = "latest") -> Path:
    """Сохраняет модель и scheduler."""
    path = Path(output_dir) / "checkpoints" / name
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path / "unet")
    scheduler.save_pretrained(path / "scheduler")
    config.save_json(path / "config.json")
    return path


def train_one_epoch(
    model,
    noise_scheduler,
    optimizer,
    train_dataloader,
    lr_scheduler,
    *,
    device: str,
    epoch: int,
    global_step: int,
    conditional: bool = False,
    conditional_drop_prob: float = 0.0,
    null_class_label: int | None = None,
    max_train_steps: int | None = None,
):
    """Обучает модель одну эпоху."""
    model.train()
    rows: list[dict[str, Any]] = []
    progress = tqdm(train_dataloader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, batch in enumerate(progress):
        clean_images = batch["images"].to(device)
        noise = torch.randn(clean_images.shape, device=device)
        timesteps = torch.randint(
            0,
            noise_scheduler.config.num_train_timesteps,
            (clean_images.shape[0],),
            device=device,
            dtype=torch.int64,
        )
        noisy_images = noise_scheduler.add_noise(clean_images, noise, timesteps)

        if conditional:
            labels = batch["class_labels"].to(device).long()
            if conditional_drop_prob > 0:
                if null_class_label is None:
                    raise ValueError("Для conditional_drop_prob нужно передать null_class_label")
                drop_mask = torch.rand(labels.shape, device=device) < conditional_drop_prob
                labels = torch.where(drop_mask, torch.full_like(labels, null_class_label), labels)
            noise_pred = model(noisy_images, timesteps, class_labels=labels).sample
        else:
            noise_pred = model(noisy_images, timesteps).sample

        loss = F.mse_loss(noise_pred, noise)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        row = {
            "epoch": epoch,
            "batch": batch_idx,
            "step": global_step,
            "loss": float(loss.detach().cpu()),
            "lr": float(lr_scheduler.get_last_lr()[0]),
        }
        rows.append(row)
        progress.set_postfix(loss=row["loss"], lr=row["lr"])
        global_step += 1

        if max_train_steps is not None and global_step >= max_train_steps:
            break

    return rows, global_step


def train_loop(
    config: TrainingConfig,
    model,
    noise_scheduler,
    train_dataloader,
    *,
    conditional: bool = False,
    conditional_drop_prob: float = 0.0,
    null_class_label: int | None = None,
    sample_callback=None,
):
    """Запускает полный цикл обучения."""
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(output_dir / "config.json")

    model.to(config.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    total_steps = len(train_dataloader) * config.num_epochs
    if config.max_train_steps is not None:
        total_steps = min(total_steps, config.max_train_steps)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=config.lr_warmup_steps,
        num_training_steps=max(total_steps, 1),
    )

    history: list[dict[str, Any]] = []
    global_step = 0
    best_loss = float("inf")

    for epoch in range(config.num_epochs):
        rows, global_step = train_one_epoch(
            model,
            noise_scheduler,
            optimizer,
            train_dataloader,
            lr_scheduler,
            device=config.device,
            epoch=epoch,
            global_step=global_step,
            conditional=conditional,
            conditional_drop_prob=conditional_drop_prob,
            null_class_label=null_class_label,
            max_train_steps=config.max_train_steps,
        )
        history.extend(rows)

        if rows:
            epoch_loss = sum(row["loss"] for row in rows) / len(rows)
            if epoch_loss < best_loss:
                best_loss = epoch_loss
                save_checkpoint(output_dir, model, noise_scheduler, config, name="best_loss")

        frame = pd.DataFrame(history)
        frame.to_csv(output_dir / "loss_history.csv", index=False)

        if sample_callback and ((epoch + 1) % config.save_image_epochs == 0 or epoch == config.num_epochs - 1):
            sample_callback(epoch, model, noise_scheduler)
        if (epoch + 1) % config.save_model_epochs == 0 or epoch == config.num_epochs - 1:
            save_checkpoint(output_dir, model, noise_scheduler, config, name="latest")
        if config.max_train_steps is not None and global_step >= config.max_train_steps:
            break

    (output_dir / "training_summary.json").write_text(
        json.dumps({"global_step": global_step, "best_loss": best_loss}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return pd.DataFrame(history)
