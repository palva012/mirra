"""Loads the pretrained AI models, once, on first use.

All three models are open and come from Hugging Face. Licenses:

- Person detector: facebook/detr-resnet-50, Apache-2.0.
  Trained on COCO (annotations CC BY 4.0).
- Clothes segmenter: mattmdjaga/segformer_b2_clothes, MIT on the model card.
  It was fine-tuned on the ATR human-parsing dataset, which was released for
  research. Fine for prototyping. Before selling a product we should retrain
  on commercially licensed data or swap the model (see docs/PLAN.md).
- Fingerprint model: openai/clip-vit-base-patch32, MIT.
"""

from __future__ import annotations

from functools import lru_cache

DETECTOR_ID = "facebook/detr-resnet-50"
SEGMENTER_ID = "mattmdjaga/segformer_b2_clothes"
CLIP_ID = "openai/clip-vit-base-patch32"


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

    processor = AutoImageProcessor.from_pretrained(DETECTOR_ID)
    model = DetrForObjectDetection.from_pretrained(DETECTOR_ID).to(device()).eval()
    return processor, model


@lru_cache(maxsize=1)
def segmenter():
    from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

    processor = AutoImageProcessor.from_pretrained(SEGMENTER_ID)
    model = SegformerForSemanticSegmentation.from_pretrained(SEGMENTER_ID).to(device()).eval()
    return processor, model


@lru_cache(maxsize=1)
def clip():
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    model = CLIPModel.from_pretrained(CLIP_ID).to(device()).eval()
    return processor, model
