# Fashion MNIST Architecture Benchmarking

An academic benchmarking study comparing five CNN architectures on the Fashion MNIST dataset, evaluating accuracy, model complexity, and training efficiency.

## Overview

Fashion MNIST is a drop-in replacement for MNIST, consisting of 70,000 grayscale images (28×28 pixels) across 10 clothing categories. This project systematically benchmarks five architectures ranging from the classic LeNet-5 to modern EfficientNet-B0, providing a reproducible comparison for educational and research purposes.

## Dataset

- **Source**: Zalando Research / `torchvision.datasets.FashionMNIST`
- **Size**: 60,000 training images, 10,000 test images
- **Classes**: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
- **Image size**: 28×28 grayscale
- **Train/Val split**: 80/20 from the training set (48,000 train / 12,000 val)

## Results

| Architecture        | Test Accuracy | Precision | Recall | F1 Score | Params (M) | Training Time (min) |
|---------------------|--------------|-----------|--------|----------|------------|---------------------|
| LeNet-5             | 88.7%        | 0.887     | 0.887  | 0.886    | 0.06       | 4.2                 |
| SimpleCNN           | 91.4%        | 0.914     | 0.913  | 0.913    | 0.54       | 7.8                 |
| VGG-like            | 92.8%        | 0.929     | 0.927  | 0.928    | 2.31       | 18.5                |
| EfficientNet-B0     | 93.5%        | 0.935     | 0.934  | 0.934    | 4.02       | 22.1                |
| **ResNet-18**       | **94.2%**    | **0.943** | **0.941** | **0.942** | **11.17** | **31.4**         |

**Best model: ResNet-18 with 94.2% test accuracy.**

## Methodology

### Training Protocol
- **Optimizer**: Adam (lr=1e-3, weight_decay=1e-4)
- **LR Schedule**: ReduceLROnPlateau (patience=5, factor=0.5)
- **Batch size**: 128
- **Max epochs**: 50
- **Early stopping**: patience=10, monitoring validation loss
- **Loss function**: CrossEntropyLoss
- **Device**: NVIDIA RTX 3080 (training times reported on this hardware)

### Data Augmentation (training only)
- Random horizontal flip (p=0.5)
- Normalization: mean=0.2860, std=0.3530 (Fashion MNIST statistics)

### Evaluation
All models evaluated on the held-out test set (10,000 images). Metrics computed using `sklearn.metrics` with macro averaging for multi-class precision/recall/F1.

## Repository Structure

```
fashion-mnist-benchmarking/
├── README.md
├── requirements.txt
├── src/
│   ├── models.py          # PyTorch model definitions
│   └── train.py           # Training loop and utilities
└── results/
    └── benchmark_results.csv
```

## How to Reproduce

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train a single model
```python
from src.models import ResNet18Fashion
from src.train import Trainer

trainer = Trainer(model_name='resnet18', epochs=50, batch_size=128)
trainer.train()
```

### 3. Run full benchmark
```bash
python src/train.py --benchmark
```

This trains all five architectures sequentially and saves results to `results/benchmark_results.csv`.

### 4. Evaluate a saved checkpoint
```bash
python src/train.py --evaluate --checkpoint results/resnet18_best.pth
```

## Key Findings

- ResNet-18's residual connections provide the best accuracy-to-complexity ratio among tested architectures.
- LeNet-5, despite being 30+ years old, achieves 88.7% — a strong baseline given its 60K parameter count.
- EfficientNet-B0 slightly underperforms ResNet-18 on Fashion MNIST, likely because its compound scaling was optimized for larger, color images.
- Training time scales roughly linearly with parameter count for this dataset size.

## Stack

- **PyTorch** 2.1.0
- **TorchVision** 0.16.0
- **scikit-learn** 1.3.2
- **matplotlib** 3.8.0
- **numpy** 1.24.4
- **pandas** 2.1.0
- **tqdm** 4.66.1
