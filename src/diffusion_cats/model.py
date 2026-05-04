from diffusers import DDPMScheduler, UNet2DModel

from diffusion_cats.config import TrainingConfig


def create_unet(config: TrainingConfig, conditional: bool = False, num_classes: int | None = None):
    """Создаёт компактный UNet для DDPM."""
    if conditional and not num_classes:
        raise ValueError("Для conditional модели нужно передать num_classes")

    channels = tuple(config.block_out_channels)
    kwargs = {
        "sample_size": config.image_size,
        "in_channels": 3,
        "out_channels": 3,
        "layers_per_block": config.layers_per_block,
        "block_out_channels": channels,
        "down_block_types": ("DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "DownBlock2D")[: len(channels)],
        "up_block_types": ("UpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D")[: len(channels)],
        "norm_num_groups": 8,
    }
    if conditional:
        kwargs["num_class_embeds"] = num_classes
    return UNet2DModel(**kwargs)


def create_noise_scheduler(config: TrainingConfig):
    """Создаёт scheduler для прямого процесса зашумления."""
    return DDPMScheduler(num_train_timesteps=config.train_timesteps, beta_schedule=config.beta_schedule)
