
import argparse
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import functional as F
from model import get_model


def load_model(checkpoint_path, device):
    model = get_model(num_classes=2)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    return model


def detect(image_path, checkpoint_path, output_path, threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(checkpoint_path, device)

    image = Image.open(image_path).convert("RGB")
    image_tensor = F.to_tensor(image).to(device)

    with torch.no_grad():
        prediction = model([image_tensor])[0]

    draw = ImageDraw.Draw(image)
    count = 0

    for box, label, score in zip(
        prediction["boxes"],
        prediction["labels"],
        prediction["scores"]
    ):
        if label.item() == 1 and score.item() >= threshold:
            x1, y1, x2, y2 = box.cpu().tolist()

            draw.rectangle(
                [x1, y1, x2, y2],
                outline="red",
                width=3
            )
            draw.text(
                (x1, max(0, y1 - 15)),
                f"Person: {score.item():.2f}",
                fill="red"
            )
            count += 1

    image.save(output_path)
    print(f"Detected people: {count}")
    print(f"Saved result to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="result.jpg")
    parser.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args()

    detect(
        args.image,
        args.checkpoint,
        args.output,
        args.threshold
    )
