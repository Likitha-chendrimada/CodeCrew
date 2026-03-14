import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import tlc
from tqdm import tqdm
from pathlib import Path
import random
import numpy as np
import os

EPOCHS = 10
BATCH_SIZE = 16
LEARNING_RATE = 0.0001
RANDOM_SEED = 42

PROJECT_NAME = "Chihuahua-Muffin"
DATASET_NAME = "chihuahua-muffin"

NUM_CLASSES = 2
CLASS_NAMES = ["chihuahua", "muffin", "undefined"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print("ResNet-18: random init (no pretrained weights — competition rules)")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[OK] Random seed set to {seed}")


class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.resnet = models.resnet18(weights=None)
        features = self.resnet.fc.in_features

        self.resnet.fc = nn.Identity()

        self.classifier = nn.Sequential(
            nn.Linear(features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        features = self.resnet(x)
        return self.classifier(features)


train_transform = transforms.Compose([
    transforms.Resize(128),
    transforms.RandomCrop(128),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(0, shear=10, scale=(0.8,1.2)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225]),
])


val_transform = transforms.Compose([
    transforms.Resize(128),
    transforms.CenterCrop(128),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225]),
])


def train_fn(sample):

    image = Image.open(sample["image"])

    if image.mode != "RGB":
        image = image.convert("RGB")

    return train_transform(image), sample["label"]


def val_fn(sample):

    image = Image.open(sample["image"])

    if image.mode != "RGB":
        image = image.convert("RGB")

    return val_transform(image), sample["label"]


def train():

    set_seed(RANDOM_SEED)

    base_path = Path(__file__).parent

    tlc.register_project_url_alias(
        token="CHIHUAHUA_MUFFIN_DATA",
        path=str(base_path.absolute()),
        project=PROJECT_NAME,
    )

    print("[OK] Registered data path")

    print("\nLoading 3LC tables...")

    train_table = tlc.Table.from_names(
        project_name=PROJECT_NAME,
        dataset_name=DATASET_NAME,
        table_name="train",
    ).latest()

    val_table = tlc.Table.from_names(
        project_name=PROJECT_NAME,
        dataset_name=DATASET_NAME,
        table_name="val",
    ).latest()

    print("Train samples:", len(train_table))
    print("Val samples:", len(val_table))

    class_names = list(train_table.get_simple_value_map("label").values())
    print("Classes:", class_names)

    train_table.map(train_fn)
    val_table.map(val_fn)

    train_sampler = train_table.create_sampler(exclude_zero_weights=True)

    train_loader = DataLoader(
        train_table,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=0
    )

    val_loader = DataLoader(
        val_table,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = ResNet18Classifier(NUM_CLASSES).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    best_val_accuracy = 0
    best_model_state = None

    print("\nStarting Training\n")

    for epoch in range(EPOCHS):

        model.train()

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            valid_mask = labels < NUM_CLASSES

            if valid_mask.sum() == 0:
                continue

            loss = criterion(outputs[valid_mask], labels[valid_mask])

            loss.backward()
            optimizer.step()

        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                pred = outputs.argmax(1)

                valid_mask = labels < NUM_CLASSES

                val_correct += (pred[valid_mask] == labels[valid_mask]).sum().item()
                val_total += valid_mask.sum().item()

        val_accuracy = 100 * val_correct / val_total

        scheduler.step()

        print(f"Epoch {epoch+1}/{EPOCHS} - Val Accuracy: {val_accuracy:.2f}%")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_model_state = model.state_dict().copy()
            print("New best model")

    print("\nBest Validation Accuracy:", best_val_accuracy)

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    torch.save(model.state_dict(), "best_model.pth")

    print("Model saved as best_model.pth")


if __name__ == "__main__":
    train()