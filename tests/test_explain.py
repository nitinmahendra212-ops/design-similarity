import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from designsim.explain import (
    SimilarityGradCAM,
    center_crop_like_eval,
    default_target_layer,
    overlay,
    tokens_to_map,
)
from designsim.model import build_model


class LeftHalfCNN(nn.Module):
    """Embedding depends only on the left half of the feature map."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.features = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
        self.dim = 16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        mask = torch.zeros_like(f)
        mask[..., : f.shape[-1] // 2] = 1
        return (f * mask).mean(dim=(2, 3))


class Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, 2, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    """CLS-token ViT, same structure as DINOv2 at toy size."""

    def __init__(self, dim: int = 16, patch: int = 8, depth: int = 2) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(len(t), -1, -1), t], dim=1)
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t)[:, 0]


def _image(seed: int = 0, size: int = 32) -> torch.Tensor:
    return torch.rand(3, size, size, generator=torch.Generator().manual_seed(seed))


def test_tokens_to_map_layouts():
    conv = torch.randn(2, 4, 3, 3)
    assert tokens_to_map(conv, 2) is conv
    tokens = torch.randn(2, 1 + 16, 8)
    out = tokens_to_map(tokens, 2)
    assert out.shape == (2, 8, 4, 4)
    assert torch.equal(out[0, :, 0, 1], tokens[0, 2])
    seq_first = tokens.transpose(0, 1)
    assert torch.equal(tokens_to_map(seq_first, 2), out)
    with pytest.raises(ValueError):
        tokens_to_map(torch.randn(5), 1)


def test_default_target_layer():
    vit = TinyViT()
    assert default_target_layer(vit) is vit.blocks[-1].norm1
    model = build_model("tiny", out_dim=16, hidden_dim=0, pretrained=False)
    assert default_target_layer(model) is model.backbone.features[-1]


def test_hirescam_follows_what_the_embedding_uses():
    model = LeftHalfCNN()
    cam = SimilarityGradCAM(model, method="hirescam")
    query = _image(0)
    target = model(_image(1).unsqueeze(0))[0].detach()
    heat, sim = cam.heatmap(query, target)
    assert heat.shape == (32, 32)
    assert heat.min() >= 0 and heat.max() == pytest.approx(1.0)
    assert heat[:, :12].mean() > 0.1
    assert heat[:, 20:].max() == pytest.approx(0.0, abs=1e-6)
    expected = F.cosine_similarity(model(query.unsqueeze(0)), target.unsqueeze(0)).item()
    assert sim == pytest.approx(expected, abs=1e-5)


def test_gradcam_on_cnn():
    model = LeftHalfCNN()
    heat, _ = SimilarityGradCAM(model).heatmap(_image(0), model(_image(1).unsqueeze(0))[0].detach())
    assert heat.shape == (32, 32) and heat.max() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        SimilarityGradCAM(model, method="saliency")


def test_vit_heatmap_is_not_empty():
    model = TinyViT()
    for p in model.parameters():
        p.requires_grad_(False)  # frozen backbone still gets a map
    cam = SimilarityGradCAM(model)
    q_map, m_map, sim = cam.pair(_image(0), _image(1))
    assert q_map.shape == m_map.shape == (32, 32)
    assert q_map.max() == pytest.approx(1.0)
    assert -1.0 <= sim <= 1.0
    assert all(p.grad is None for p in model.parameters())


def test_embedding_model_with_head():
    model = build_model("tiny", out_dim=16, hidden_dim=0, pretrained=False)
    heat, _ = SimilarityGradCAM(model).heatmap(_image(0, 64), torch.randn(16))
    assert heat.shape == (64, 64) and np.isfinite(heat).all()


def test_overlay_and_crop():
    img = Image.new("RGB", (120, 80), (255, 255, 255))
    crop = center_crop_like_eval(img, 64)
    assert crop.size == (64, 64)
    heat = np.zeros((64, 64), dtype=np.float32)
    heat[:, 32:] = 1.0
    out = overlay(crop, heat, alpha=0.5)
    arr = np.asarray(out)
    assert out.size == (64, 64)
    assert not np.array_equal(arr[:, 0], arr[:, -1])


def test_explain_matches_with_checker(c2s_root, tmp_path):
    from designsim.augment import eval_transform
    from designsim.check import DesignChecker
    from designsim.data import C2SIndex, ImageListDataset
    from designsim.embed import embed_dataset
    from designsim.explain import explain_matches, resolve_image, save_explanation_grid
    from designsim.index import GalleryIndex

    torch.manual_seed(0)
    model = build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False).eval()
    index = C2SIndex(c2s_root)
    _, items = index.retrieval_sets("test")
    transform = eval_transform(64)
    emb = embed_dataset(model, ImageListDataset(index, items, transform), batch_size=4, device="cpu")
    gallery = GalleryIndex(emb.vectors.shape[1])
    gallery.add(emb.vectors, emb.ids, emb.paths)
    checker = DesignChecker(model, gallery, transform, k=3, device="cpu")

    query = resolve_image(items[0][0], c2s_root)
    assert query.exists()
    out = explain_matches(checker, query, image_root=c2s_root, n=2)
    assert len(out) == 2
    assert out[0].item_id == items[0][1]
    assert out[0].similarity == pytest.approx(1.0, abs=1e-3)
    assert out[0].query_overlay.size == out[0].match_overlay.size == (64, 64)
    png = save_explanation_grid(out, tmp_path / "grid.png", title="test")
    assert png.stat().st_size > 0


def test_explain_script(c2s_root, tmp_path):
    import importlib.util
    from pathlib import Path

    from designsim.data import C2SIndex
    from designsim.model import save_model

    scripts = Path(__file__).resolve().parents[1] / "scripts"

    def load(name):
        spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    ckpt = save_model(build_model("tiny", out_dim=32, hidden_dim=0, pretrained=False), tmp_path / "m.pt", "tiny")
    gallery = tmp_path / "gallery"
    args = ["--checkpoint", str(ckpt), "--root", str(c2s_root), "--out", str(gallery), "--image-size", "64"]
    assert load("build_gallery").main(args) == 0
    photo = c2s_root / C2SIndex(c2s_root).retrieval_sets("test")[0][0][0]
    out = tmp_path / "explain.png"
    args = [str(photo), "--checkpoint", str(ckpt), "--gallery", str(gallery), "--image-root", str(c2s_root),
            "--image-size", "64", "--n", "2", "--device", "cpu", "--method", "hirescam", "--out", str(out)]
    assert load("explain_match").main(args) == 0
    assert out.exists()
