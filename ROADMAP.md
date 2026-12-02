# Roadmap

## Data
- [x] Dataset class for consumer-to-shop pairs (image paths, item ids, splits)
- [x] Tiny synthetic image fixture for tests
- [x] Augmentation pipeline (crop, colour jitter, perspective) to mimic phone photos

## Baseline retrieval
- [x] Frozen pretrained backbone embedding extractor (DINOv2 / CLIP)
- [x] FAISS index build and query module
- [x] Retrieval metrics: Recall@K, mAP, with tests
- [x] Baseline evaluation script and results table

## Metric learning
- [x] Projection head on top of the backbone
- [x] Contrastive / triplet loss with in-batch hard negative mining
- [x] Training loop (PyTorch, mixed precision, checkpointing)
- [x] Colab notebook for GPU training runs
- [x] Compare fine-tuned vs frozen baseline

## Logo detection
- [x] LogoDet-3K to YOLO format converter
- [x] YOLO training config and script
- [ ] Detection evaluation (mAP@0.5, mAP@0.5:0.95)

## Combined pipeline
- [ ] Single `check_design(image)` function returning similarity score, matches and logos
- [ ] Grad-CAM visualisation of what drives a match
- [ ] Gradio demo app

## Write-up
- [ ] Results and example outputs in README
- [x] CI (GitHub Actions running tests)
