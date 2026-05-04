import json
from pathlib import Path

import numpy as np
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

def compute_fid(real_images, generated_images) -> float:
    """Считает FID через torchmetrics."""
    def to_uint8_tensor(images):
        tensors = []
        for image in images:
            arr = np.asarray(image.convert("RGB").resize((299, 299)), dtype="uint8")
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        return torch.stack(tensors)

    fid = FrechetInceptionDistance(feature=64, normalize=False)
    fid.update(to_uint8_tensor(real_images), real=True)
    fid.update(to_uint8_tensor(generated_images), real=False)
    return float(fid.compute())


def write_metric_report(path: str | Path, metrics: dict[str, float]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
