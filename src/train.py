"""
Training script for Fashion MNIST benchmarking.

Usage:
    # Train a single model
    python src/train.py --model resnet18 --epochs 50

    # Run full benchmark (all 5 architectures)
    python src/train.py --benchmark

    # Evaluate a saved checkpoint
    python src/train.py --evaluate --checkpoint results/resnet18_best.pth --model resnet18
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, precision_recall_fscore_support
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from tqdm import tqdm

from models import get_model

# Fashion MNIST dataset statistics
FMNIST_MEAN = 0.2860
FMNIST_STD = 0.3530

NUM_CLASSES = 10
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    val_fraction: float = 0.2,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, validation, and test DataLoaders for Fashion MNIST.

    Args:
        data_dir: Directory to download/cache the dataset.
        batch_size: Mini-batch size.
        val_fraction: Fraction of the training set to use for validation.
        num_workers: DataLoader worker processes.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(FMNIST_MEAN,), std=(FMNIST_STD,)),
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(FMNIST_MEAN,), std=(FMNIST_STD,)),
    ])

    full_train = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    train_set, val_set = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    # Use eval transform for validation split
    val_set.dataset.transform = eval_transform

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, test_loader


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss: Optional[float] = None
        self.triggered = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            return False
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        if self.counter >= self.patience:
            self.triggered = True
            return True
        return False


class Trainer:
    """
    Manages the full training lifecycle for a single model.

    Args:
        model_name: Architecture name (see models.get_model).
        epochs: Maximum training epochs.
        batch_size: Mini-batch size.
        lr: Initial learning rate.
        weight_decay: L2 regularisation strength.
        early_stopping_patience: Epochs without val loss improvement before stopping.
        lr_patience: ReduceLROnPlateau patience.
        data_dir: Dataset cache directory.
        device: 'cuda', 'mps', or 'cpu'. Auto-detected if None.
    """

    def __init__(
        self,
        model_name: str = "resnet18",
        epochs: int = 50,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        early_stopping_patience: int = 10,
        lr_patience: int = 5,
        data_dir: str = "./data",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.early_stopping_patience = early_stopping_patience
        self.lr_patience = lr_patience
        self.data_dir = data_dir

        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"[Trainer] Using device: {self.device}")

        # Build components
        self.model = get_model(model_name).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5,
            patience=self.lr_patience, verbose=True,
        )
        self.early_stopping = EarlyStopping(patience=self.early_stopping_patience)

        self.train_loader, self.val_loader, self.test_loader = get_dataloaders(
            data_dir=self.data_dir, batch_size=self.batch_size
        )

        param_count = self.model.count_parameters() if hasattr(self.model, "count_parameters") \
            else sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[Trainer] Model: {model_name} | Parameters: {param_count:,}")

    def train_epoch(self) -> Tuple[float, float]:
        """
        Run one training epoch.

        Returns:
            (avg_loss, accuracy) over the training set.
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc="  Train", leave=False)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = running_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def evaluate(
        self, loader: Optional[DataLoader] = None, return_preds: bool = False
    ) -> Dict:
        """
        Evaluate the model on a DataLoader.

        Args:
            loader: DataLoader to evaluate on. Defaults to val_loader.
            return_preds: If True, include raw predictions in the return dict.

        Returns:
            Dict with keys: loss, accuracy, [all_preds, all_labels].
        """
        if loader is None:
            loader = self.val_loader

        self.model.eval()
        running_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        avg_loss = running_loss / len(all_labels)
        accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)

        result = {"loss": avg_loss, "accuracy": accuracy}
        if return_preds:
            result["all_preds"] = all_preds
            result["all_labels"] = all_labels
        return result

    def train(self) -> Dict:
        """
        Full training loop with early stopping and checkpoint saving.

        Returns:
            Dict with final test metrics.
        """
        best_val_loss = float("inf")
        checkpoint_path = RESULTS_DIR / f"{self.model_name}_best.pth"
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        print(f"\n{'='*60}")
        print(f"Training: {self.model_name}")
        print(f"{'='*60}")

        start_time = time.time()

        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)
            val_loss = val_metrics["loss"]
            val_acc = val_metrics["accuracy"]

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            self.scheduler.step(val_loss)

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "val_loss": val_loss,
                        "val_acc": val_acc,
                    },
                    checkpoint_path,
                )

            print(
                f"Epoch [{epoch:3d}/{self.epochs}] "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

            if self.early_stopping(val_loss):
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        training_time = (time.time() - start_time) / 60.0  # in minutes

        # Load best checkpoint for final evaluation
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        test_metrics = self.evaluate(self.test_loader, return_preds=True)
        all_preds = test_metrics["all_preds"]
        all_labels = test_metrics["all_labels"]

        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average="macro"
        )

        print(f"\n{'='*60}")
        print(f"Final Test Results — {self.model_name}")
        print(f"  Accuracy : {test_metrics['accuracy']:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall   : {recall:.4f}")
        print(f"  F1       : {f1:.4f}")
        print(f"  Training time: {training_time:.1f} min")
        print(f"{'='*60}\n")

        print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

        return {
            "model": self.model_name,
            "accuracy": round(test_metrics["accuracy"], 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "training_time_minutes": round(training_time, 1),
            "history": history,
        }


def run_benchmark() -> None:
    """Train all five architectures and save results to CSV."""
    model_names = ["lenet5", "simplecnn", "vgg", "efficientnet", "resnet18"]
    rows = []

    for name in model_names:
        trainer = Trainer(model_name=name, epochs=50)
        result = trainer.train()
        param_count = sum(
            p.numel() for p in trainer.model.parameters() if p.requires_grad
        )
        rows.append({
            "model": name,
            "accuracy": result["accuracy"],
            "precision": result["precision"],
            "recall": result["recall"],
            "f1": result["f1"],
            "params_millions": round(param_count / 1e6, 2),
            "training_time_minutes": result["training_time_minutes"],
        })

    df = pd.DataFrame(rows)
    out_path = RESULTS_DIR / "benchmark_results.csv"
    df.to_csv(out_path, index=False)
    print(f"\nBenchmark results saved to {out_path}")
    print(df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Fashion MNIST Benchmarking")
    parser.add_argument("--model", type=str, default="resnet18",
                        help="Model name: lenet5, simplecnn, resnet18, vgg, efficientnet")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--benchmark", action="store_true",
                        help="Run full benchmark across all architectures")
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate a saved checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint for --evaluate mode")
    parser.add_argument("--data_dir", type=str, default="./data")
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark()
    elif args.evaluate:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for --evaluate mode")
        trainer = Trainer(model_name=args.model, data_dir=args.data_dir)
        state = torch.load(args.checkpoint, map_location=trainer.device)
        trainer.model.load_state_dict(state["model_state_dict"])
        metrics = trainer.evaluate(trainer.test_loader, return_preds=True)
        print(f"Test accuracy: {metrics['accuracy']:.4f}")
    else:
        trainer = Trainer(
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            data_dir=args.data_dir,
        )
        trainer.train()


if __name__ == "__main__":
    main()
