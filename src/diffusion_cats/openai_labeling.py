import base64
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pandas as pd
from openai import OpenAI
from PIL import Image
from tqdm.auto import tqdm


LABEL_NAMES = ["dark", "tabby_gray", "light_or_orange"]


@dataclass(slots=True)
class LabelingConfig:
    model: str = "gpt-4.1-mini"
    image_size: int = 256
    output_dir: str = "runs/labels"


def image_to_data_url(image: Image.Image, image_size: int = 256) -> str:
    """Готовит изображение для отправки в OpenAI API."""
    prepared = image.convert("RGB")
    prepared.thumbnail((image_size, image_size))
    buffer = BytesIO()
    prepared.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def _label_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": LABEL_NAMES},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "notes": {"type": "string"},
        },
        "required": ["label", "confidence", "notes"],
        "additionalProperties": False,
    }


def label_cat_image(client: OpenAI, image: Image.Image, config: LabelingConfig) -> dict:
    """Размечает одно изображение кота."""
    response = client.responses.create(
        model=config.model,
        input=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "Classify the cat image into exactly one label. "
                            "Use dark for black or very dark cats, tabby_gray for gray/brown tabby or mixed neutral cats, "
                            "and light_or_orange for white, cream, ginger, orange, or very light cats. "
                            "Focus on the cat, not the background. Return only the JSON object."
                        ),
                    },
                    {"type": "input_image", "image_url": image_to_data_url(image, config.image_size)},
                ],
            }
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "cat_color_label",
                "schema": _label_schema(),
                "strict": True,
            }
        },
    )
    data = json.loads(response.output_text)
    data["label_id"] = LABEL_NAMES.index(data["label"])
    return data


def create_openai_label_files(dataset, config: LabelingConfig = LabelingConfig()) -> tuple[Path, Path]:
    """Создаёт raw CSV и файл для ручной проверки."""
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "openai_labels_raw.csv"
    review_path = output_dir / "openai_labels_review.csv"

    client = OpenAI()
    rows = []
    for image_id, row in enumerate(tqdm(dataset, desc="OpenAI labels")):
        result = label_cat_image(client, row["image"], config)
        rows.append(
            {
                "image_id": image_id,
                "label": result["label"],
                "label_id": result["label_id"],
                "confidence": result["confidence"],
                "notes": result["notes"],
                "final_label": result["label"],
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(raw_path, index=False)
    frame.to_csv(review_path, index=False)
    return raw_path, review_path


def load_reviewed_labels(path: str | Path) -> pd.DataFrame:
    """Загружает проверенную таблицу меток."""
    frame = pd.read_csv(path)
    required = {"image_id", "final_label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"В таблице меток не хватает колонок: {sorted(missing)}")

    bad_labels = sorted(set(frame["final_label"]) - set(LABEL_NAMES))
    if bad_labels:
        raise ValueError(f"Неизвестные final_label: {bad_labels}")
    if "confidence" not in frame.columns:
        frame["confidence"] = 1.0
    if "notes" not in frame.columns:
        frame["notes"] = "manual"

    frame = frame.sort_values("image_id").reset_index(drop=True)
    expected_ids = list(range(len(frame)))
    actual_ids = frame["image_id"].astype(int).tolist()
    if actual_ids != expected_ids:
        raise ValueError("image_id должны идти подряд от 0 до len(dataset)-1")

    frame["final_label_id"] = frame["final_label"].map({name: idx for idx, name in enumerate(LABEL_NAMES)}).astype(int)
    return frame
