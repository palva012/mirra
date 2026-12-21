"""Tests for the wardrobe store and colour naming. No AI models needed."""

import numpy as np
from PIL import Image

from wardrobe import DetectedItem, Wardrobe
from wardrobe.colors import color_name, dominant_rgb


def fake_item(vec, category="top", rgb=(25, 35, 75), subtype="jacket"):
    v = np.asarray(vec, dtype=np.float32)
    v = v / np.linalg.norm(v)
    return DetectedItem(category, subtype, 0.9, color_name(rgb), rgb, v, Image.new("RGB", (8, 8)), 64)


def rand_vec(seed):
    return np.random.default_rng(seed).normal(size=768)


def test_new_then_match(tmp_path):
    closet = Wardrobe(tmp_path, keep_thumbnails=True)
    base = rand_vec(1)
    first = closet.match(fake_item(base))
    assert first.status == "new"
    saved = closet.add(first.detected)
    assert saved.name == "navy jacket"
    assert (tmp_path / saved.thumbnail).exists()

    # Same jacket, slightly different photo -> match.
    again = closet.match(fake_item(base + 0.2 * rand_vec(2)))
    assert again.status == "match" and again.item.id == saved.id

    # A different jacket -> new.
    other = closet.match(fake_item(rand_vec(3)))
    assert other.status == "new"


def test_category_must_agree(tmp_path):
    closet = Wardrobe(tmp_path)
    v = rand_vec(4)
    closet.add(fake_item(v, category="top"))
    assert closet.match(fake_item(v, category="pants", subtype="jeans")).status == "new"


def test_colour_penalty(tmp_path):
    closet = Wardrobe(tmp_path)
    v = rand_vec(5)
    saved = closet.add(fake_item(v, rgb=(25, 35, 75)))
    same = closet.score(saved, fake_item(v, rgb=(25, 35, 75)))
    red = closet.score(saved, fake_item(v, rgb=(190, 30, 40)))
    assert same > red


def test_save_and_reload(tmp_path):
    closet = Wardrobe(tmp_path)
    item = closet.add(fake_item(rand_vec(6)), name="navy bomber")
    closet.record_sighting(item, fake_item(rand_vec(6)))
    again = Wardrobe(tmp_path)
    assert again.get("navy bomber").times_seen == 2
    assert len(again.get(item.id).views) == 2


def test_default_names_unique(tmp_path):
    closet = Wardrobe(tmp_path)
    a = closet.add(fake_item(rand_vec(7)))
    b = closet.add(fake_item(rand_vec(8)))
    assert a.name != b.name


def test_colour_names():
    assert color_name((20, 30, 80)) == "navy"
    assert color_name((250, 250, 250)) == "white"
    pixels = np.array([[200, 20, 30]] * 90 + [[255, 255, 255]] * 10)
    assert color_name(dominant_rgb(pixels)) == "red"


def test_sizes():
    from wardrobe.sizes import parse_size

    assert parse_size("m", "top").canonical == "M"
    assert parse_size("EU 48", "top").canonical == "M"
    assert parse_size("40", "top", region="IN").canonical == "L"
    assert parse_size("32", "pants").canonical == "waist 32"
    assert parse_size("EU 48", "pants").canonical == "waist 32"
    assert parse_size("UK 9", "shoes").canonical == "EU 42.5"
    assert parse_size("US 10", "shoes").canonical == "EU 43"
    weird = parse_size("one size", "hat")
    assert weird.entered == "one size" and weird.canonical is None


def test_size_and_style_saved(tmp_path):
    closet = Wardrobe(tmp_path)
    det = fake_item(rand_vec(9))
    det.attributes = {"fit": ("slim fit", 0.7), "sleeve": ("short sleeve", 0.9)}
    item = closet.add(det, size="UK 40", brand="Zara")
    assert item.attributes == {"fit": "slim fit", "sleeve": "short sleeve"}
    assert item.size["region"] == "UK" and item.brand == "Zara"
    closet.set_attribute(item.id, "fit", "regular fit")
    assert Wardrobe(tmp_path).get(item.id).attributes["fit"] == "regular fit"


def test_no_pictures_by_default(tmp_path):
    closet = Wardrobe(tmp_path)
    item = closet.add(fake_item(rand_vec(10)))
    assert item.thumbnail is None
    assert not (tmp_path / "thumbnails").exists()


def test_models_never_go_online_without_download(tmp_path, monkeypatch):
    import pytest
    from wardrobe import models

    monkeypatch.setattr(models, "MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        models._offline(models.FASHION_ID)
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
