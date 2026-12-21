"""Step 1: find the people in a picture."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from . import models


@dataclass
class PersonBox:
    box: tuple[int, int, int, int]  # left, top, right, bottom in pixels
    score: float

    @property
    def area(self) -> int:
        l, t, r, b = self.box
        return max(0, r - l) * max(0, b - t)


def find_people(image: Image.Image, min_score: float = 0.8, pad: float = 0.05) -> list[PersonBox]:
    """Return a box around each person, biggest first.

    `pad` grows each box a little so we don't clip shoes or hats.
    """
    import torch

    processor, model = models.detector()
    inputs = processor(images=image, return_tensors="pt").to(models.device())
    with torch.no_grad():
        outputs = model(**inputs)
    target = torch.tensor([[image.height, image.width]])
    result = processor.post_process_object_detection(outputs, threshold=min_score, target_sizes=target)[0]

    person_id = next(i for i, name in model.config.id2label.items() if name == "person")
    people = []
    for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
        if int(label) != person_id:
            continue
        l, t, r, b = box.tolist()
        dx, dy = (r - l) * pad, (b - t) * pad
        l, t = max(0, l - dx), max(0, t - dy)
        r, b = min(image.width, r + dx), min(image.height, b + dy)
        people.append(PersonBox((int(l), int(t), int(r), int(b)), float(score)))
    return sorted(people, key=lambda p: p.area, reverse=True)
