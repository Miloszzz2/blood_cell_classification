"""
Moduł deep_models.py
Dataset PyTorch, architektura MobileNetV2 (transfer learning), dobór urządzenia (mps/cpu)
oraz funkcje do treningu z optymalizatorem AdamW i ewaluacji.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models, transforms


CLASS_NAMES = ["eosinophil", "lymphocyte", "monocyte", "neutrophil"]
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def get_device() -> torch.device:
    """Zwraca preferowane urządzenie obliczeniowe (Apple Silicon MPS, CUDA lub CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Zwraca krotkę transformacji (train_transforms, eval_transforms)."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return train_tf, eval_tf


class LeukocyteDataset(Dataset):
    """Dataset wczytujący obrazy leukocytów na podstawie pliku CSV (filepath, label)."""

    def __init__(
        self,
        csv_path: str,
        transform: Optional[transforms.Compose] = None,
        root_dir: str = ".",
    ) -> None:
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.root_dir = Path(root_dir)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.root_dir / row["filepath"]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label_idx = CLASS_TO_IDX[row["label"]]
        return image, label_idx


def build_mobilenet_v2(
    num_classes: int = 4,
    freeze_extractor: bool = True,
) -> nn.Module:
    """Ładuje MobileNetV2 z wagami ImageNet, zamraża cechy i podmienia głowicę klasyfikacyjną."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    if freeze_extractor:
        for param in model.features.parameters():
            param.requires_grad = False

    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model


def train_one_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Przeprowadza jedną epokę treningu i zwraca (średni_loss, accuracy)."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)

    return running_loss / total, correct / total


def evaluate_deep_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    """Ewaluuje model na walidacji lub teście. Zwraca (loss, acc, true_labels, pred_labels)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    true_labels: List[int] = []
    pred_labels: List[int] = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.size(0)

            true_labels.extend(labels.cpu().tolist())
            pred_labels.extend(preds.cpu().tolist())

    return running_loss / total, correct / total, true_labels, pred_labels
