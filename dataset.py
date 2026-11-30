import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T

def convert_yolo_to_fasterrcnn(image_path, label_path):
    with Image.open(image_path) as img:
        width, height = img.size
    boxes = []
    labels = []
    text = label_path.read_text().strip()
    if text:
        for line in text.splitlines():
            values = line.split()
            class_id = int(values[0])
            cx, cy, bw, bh = map(float, values[1:5])
            if class_id != 0:
                continue
            x1 = (cx - bw / 2) * width
            y1 = (cy - bh / 2) * height
            x2 = (cx + bw / 2) * width
            y2 = (cy + bh / 2) * height
            x1 = max(0, min(x1, width))
            y1 = max(0, min(y1, height))
            x2 = max(0, min(x2, width))
            y2 = max(0, min(y2, height))
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(1)
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64)
    }

class SurvivorDataset(Dataset):
    def __init__(self, data):
        self.data = data
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        image_path, label_path = self.data[idx]
        image = Image.open(image_path).convert("RGB")
        image = T.ToTensor()(image)
        converted = convert_yolo_to_fasterrcnn(image_path, label_path)
        boxes = converted["boxes"]
        labels = converted["labels"]
        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64)
        }
        return image, target
