import random

import numpy as np
import torch
from PIL import Image

from designsim.augment import RandomJpeg, denormalize, eval_transform, phone_photo_transform
from designsim.synthetic import render_garment


def _img() -> Image.Image:
    design = {"base": (120, 40, 40), "stripe": (250, 250, 250), "period": 6, "vertical": True, "motif": 0, "motif_colour": (0, 0, 200)}
    return render_garment(design, size=80)


def test_train_transform_shape_and_randomness():
    tf = phone_photo_transform(size=32)
    torch.manual_seed(0)
    a = tf(_img())
    b = tf(_img())
    assert a.shape == (3, 32, 32) and a.dtype == torch.float32
    assert not torch.allclose(a, b)


def test_train_transform_seeded():
    tf = phone_photo_transform(size=32)
    random.seed(5)
    torch.manual_seed(5)
    a = tf(_img())
    random.seed(5)
    torch.manual_seed(5)
    b = tf(_img())
    assert torch.allclose(a, b)


def test_zero_strength_keeps_colours():
    img = _img()
    torch.manual_seed(0)
    out = denormalize(phone_photo_transform(size=80, strength=0.0)(img))
    src = torch.from_numpy(np.asarray(img, dtype=np.float32)).mean(dim=(0, 1)) / 255
    assert out.shape == (3, 80, 80)
    assert torch.allclose(out.mean(dim=(1, 2)), src, atol=0.06)


def test_eval_transform_is_deterministic():
    tf = eval_transform(size=32)
    assert torch.equal(tf(_img()), tf(_img()))


def test_denormalize_roundtrip():
    x = eval_transform(size=16)(_img())
    y = denormalize(x)
    assert y.min() >= 0 and y.max() <= 1


def test_random_jpeg_keeps_size_and_changes_pixels():
    img = _img()
    out = RandomJpeg(quality=(10, 10), p=1.0)(img)
    assert out.size == img.size and out.mode == "RGB"
    assert np.abs(np.asarray(out, dtype=np.int16) - np.asarray(img, dtype=np.int16)).mean() > 0.5
    assert RandomJpeg(p=0.0)(img) is img
