# Обучение диффузионной модели на датасете котов

Notebook-проект по обучению небольшой DDPM-модели на [`huggan/few-shot-cat`](https://huggingface.co/datasets/huggan/few-shot-cat) и сравнению DDPM/DDIM генерации. Основная работа: [`notebooks/diffusion_cats_ddpm_ddim.ipynb`](notebooks/diffusion_cats_ddpm_ddim.ipynb).

## Датасет

Используется `huggan/few-shot-cat`: 160 RGB-изображений котов. Изображения приводятся к `64x64` и нормализуются в диапазон `[-1, 1]`.

## Модель

Архитектура следует примеру [Hugging Face Diffusers Basic Training](https://huggingface.co/docs/diffusers/tutorials/basic_training):

- `UNet2DModel`
- `DDPMScheduler(num_train_timesteps=1000)`
- loss: `MSE(noise_pred, noise)`
- validation: периодическая генерация grid-картинок

Модель уменьшена под локальное обучение: `block_out_channels=(64, 128, 256, 256)`, `layers_per_block=2`.

## Запуск

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Для OpenAI-разметки нужен `.env`:

```text
OPENAI_API_KEY=sk-...
```

## Основные параметры

- resolution: `64x64`
- baseline epochs: `500`
- baseline batch size: `16`
- baseline optimizer steps: `5000`
- learning rate: `1e-4`
- train timesteps: `1000`
- baseline schedule: `linear`
- DDPM sample: `1000` steps
- DDIM samples: `100`, `500` steps
- device: `mps`
- seed: `42`

## Результаты

Основные артефакты:

- `runs/cats_baseline/loss_curve.png`
- `runs/cats_baseline/ddpm_samples_1000.png`
- `runs/cats_baseline/ddim_samples_100.png`
- `runs/cats_baseline/ddim_samples_500.png`
- `runs/cats_baseline/sampling_time_comparison.png`
- `runs/noise_schedule_comparison_2500.png`
- `runs/conditional_openai_labels_guidance/conditioning_guidance_1.png`
- `runs/conditional_openai_labels_guidance/conditioning_guidance_1_ddpm.png`

Baseline DDPM обучился до `best_loss ~= 0.0107`. Лучшие визуальные результаты получились у DDPM на `1000` шагах. DDIM был запущен на разных числах шагов, но в текущей конфигурации дал более шумные изображения.

## DDPM vs DDIM

| Метод | Шаги | Время на 16 изображений |
| --- | ---: | ---: |
| DDPM | 1000 | ~299 сек |
| DDIM | 100 | ~30 сек |
| DDIM | 500 | ~153 сек |

DDIM быстрее в практическом режиме, когда используется меньше шагов. При одинаковом числе шагов время DDPM и DDIM на этом запуске почти одинаковое.

## Дополнительные эксперименты

- Sampling steps: `50`, `100`, `200`, `500`, `1000`.
- Noise schedule: `linear` vs `squaredcos_cap_v2`, по `2500` training steps.
- Conditional generation: OpenAI-разметка классов `dark`, `tabby_gray`, `light_or_orange`.
- Guidance: `guidance_scale = 1.0`, `2.0`, `3.0`.
- FID: `~19.79`, из-за маленького датасета не очень показательно.

По loss в schedule-эксперименте лучше получился `linear`:

```text
linear best_loss ~= 0.0139
squaredcos_cap_v2 best_loss ~= 0.0286
```

Conditional-модель обучилась до `best_loss ~= 0.0184`, но визуальный контроль классов получился слабым. Основные причины: маленький датасет, несбалансированные классы и нестабильное качество DDIM-сэмплинга.

## Демо

GIF-и процесса генерации сохраняются в:

```text
runs/conditional_openai_labels_guidance/demo/
```

В папке есть варианты для DDIM и DDPM, например:

```text
dark_generation_guidance_2_ddim.gif
dark_generation_guidance_2_ddpm.gif
```
