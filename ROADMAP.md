# Roadmap

## Data
- [ ] Dataset class for consumer-to-shop pairs (image paths, item ids, splits)
- [ ] Tiny synthetic image fixture for tests
- [ ] Augmentation pipeline (crop, colour jitter, perspective) to mimic phone photos

## Baseline retrieval
- [ ] Frozen pretrained backbone embedding extractor (DINOv2 / CLIP)
- [ ] FAISS index build and query module
- [ ] Retrieval metrics: Recall@K, mAP, with tests
- [ ] Baseline evaluation script and results table

## Metric learning
- [ ] Projection head on top of the backbone
- [ ] Contrastive / triplet loss with in-batch hard negative mining
- [ ] Training loop (PyTorch, mixed precision, checkpointing)
- [ ] Colab notebook for GPU training runs
- [ ] Compare fine-tuned vs frozen baseline

## Logo detection
- [ ] LogoDet-3K to YOLO format converter
- [ ] YOLO training config and script
- [ ] Detection evaluation (mAP@0.5, mAP@0.5:0.95)

## Combined pipeline
- [ ] Single `check_design(image)` function returning similarity score, matches and logos
- [ ] Grad-CAM visualisation of what drives a match
- [ ] Gradio demo app

## Write-up
- [ ] Results and example outputs in README
- [ ] CI (GitHub Actions running tests)
