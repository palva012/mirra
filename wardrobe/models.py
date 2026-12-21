"""Loads the pretrained AI models, once, on first use.

All three models are open and come from Hugging Face. Licenses:

- Person detector: facebook/detr-resnet-50, Apache-2.0.
  Trained on COCO (annotations CC BY 4.0).
- Clothes segmenter: mattmdjaga/segformer_b2_clothes, MIT on the model card.
  It was fine-tuned on the ATR human-parsing dataset, which was released for
  research. Fine for prototyping. Before selling a product we should retrain
  on commercially licensed data or swap the model (see docs/PLAN.md).
- Fingerprint model: Marqo/marqo-fashionSigLIP, Apache-2.0. A SigLIP image/text
  model fine-tuned on fashion product data. It replaced openai/clip-vit-base-patch32
  after testing: it names jeans, sneakers and shirts correctly where CLIP
  didn't, and wrongly matches look-alike items about 5x less often.

Privacy: the models are downloaded ONCE into a local folder
(`python -m wardrobe download-models`). After that every model loads from that
folder with the network switched off, so no photo, fingerprint or usage data
ever goes to Hugging Face or the model makers. Nothing in this package sends
images anywhere.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

# Never send usage statistics.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

DETECTOR_ID = "facebook/detr-resnet-50"
SEGMENTER_ID = "mattmdjaga/segformer_b2_clothes"
FASHION_ID = "Marqo/marqo-fashionSigLIP"
ALL_MODELS = [DETECTOR_ID, SEGMENTER_ID, FASHION_ID]

MODELS_DIR = Path(os.environ.get("MIRRA_MODELS_DIR", Path.home() / ".mirra" / "models"))


def local_path(model_id: str) -> Path:
    return MODELS_DIR / model_id.replace("/", "__")


def download_models() -> None:
    """The only step that uses the internet: fetch the model files once."""
    from huggingface_hub import snapshot_download

    for model_id in ALL_MODELS:
        target = local_path(model_id)
        print(f"downloading {model_id} -> {target}")
        if model_id == FASHION_ID:
            patterns = ["open_clip_config.json", "open_clip_model.safetensors", "tokenizer*",
                        "special_tokens_map.json", "spiece.model"]
        else:
            patterns = ["*.json", "*.txt", "*.safetensors", "*.model"]
        snapshot_download(model_id, local_dir=target, allow_patterns=patterns)
    print("done. From now on the models load offline.")


def _offline(model_id: str) -> str:
    """Path to the local copy; switch the hub offline so nothing can phone home."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    path = local_path(model_id)
    if not path.exists():
        raise FileNotFoundError(
            f"Model {model_id} is not downloaded yet. Run once: python -m wardrobe download-models"
        )
    return str(path)


@lru_cache(maxsize=1)
def device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=1)
def detector():
    from transformers import AutoImageProcessor, DetrForObjectDetection

    path = _offline(DETECTOR_ID)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    model = DetrForObjectDetection.from_pretrained(path, local_files_only=True).to(device()).eval()
    return processor, model


@lru_cache(maxsize=1)
def segmenter():
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    path = _offline(SEGMENTER_ID)
    processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(path, local_files_only=True).to(device()).eval()
    return processor, model


@lru_cache(maxsize=1)
def fashion():
    """Returns (preprocess, tokenizer, model) for the fashion image/text model."""
    import json

    import open_clip

    path = _offline(FASHION_ID)
    # Point the tokenizer at the local copy so nothing is fetched online.
    cfg_file = Path(path) / "open_clip_config.json"
    cfg = json.loads(cfg_file.read_text())
    if cfg["model_cfg"]["text_cfg"].get("hf_tokenizer_name") != path:
        cfg["model_cfg"]["text_cfg"]["hf_tokenizer_name"] = path
        cfg_file.write_text(json.dumps(cfg, indent=2))
    model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{path}")
    tokenizer = open_clip.get_tokenizer(f"local-dir:{path}")
    return preprocess, tokenizer, model.to(device()).eval()
