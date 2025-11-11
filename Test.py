import sys
import os
import argparse
import torch
from PIL import Image
from ViT import VisionTransformer
import torchvision.transforms as transforms

# Configuration parameters
IMG_SIZE = 32
PATCH_SIZE = 4
IN_CHANNELS = 3
NUM_FEATURES = 384
DEPTH = 12
NUM_HEADS = 6
MLP_RATIO = 4.0
QKV_BIAS = True
DROP_RATE = 0.1
ATTN_DROP_RATE = 0.0
DROP_PATH_RATE = 0.1

# CIFAR-10 class names in official order
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
NUM_CLASSES = len(CLASSES)


def load_model(device: str, weights_path: str = "./results/best_vit.pth"):
    """
    Load trained Vision Transformer model with specified weights.

    Args:
        device (str): Device to load model on ('cuda' or 'cpu')
        weights_path (str): Path to saved model weights

    Returns:
        torch.nn.Module: Loaded and evaluated model
    """
    model = VisionTransformer(
        img_size=(IMG_SIZE, IMG_SIZE),
        patch_size=PATCH_SIZE,
        in_chans=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        embed_dim=NUM_FEATURES,
        depth=DEPTH,
        num_heads=NUM_HEADS,
        mlp_ratio=MLP_RATIO,
        qkv_bias=QKV_BIAS,
        drop_rate=DROP_RATE,
        attn_drop_rate=ATTN_DROP_RATE,
        drop_path_rate=DROP_PATH_RATE,
        norm_layer=torch.nn.LayerNorm,
        act_layer=torch.nn.GELU
    ).to(device)

    # Load weights with proper device mapping
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()  # Set to evaluation mode (disables dropout, etc.)
    return model


def get_transform():
    """Get the standard CIFAR-10 preprocessing transform."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        )
    ])


def predict_single(image_path: str, model, device: str):
    """
    Predict single class for input image.

    Args:
        image_path (str): Path to input image
        model: Loaded Vision Transformer model
        device (str): Device to run inference on

    Returns:
        tuple: (predicted_class, confidence, probabilities)
    """
    transform = get_transform()

    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)  # Add batch dimension

    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        pred_idx = output.argmax(dim=1).item()
        confidence = probabilities[0][pred_idx].item()

    predicted_class = CLASSES[pred_idx]
    return predicted_class, confidence, probabilities[0]


def predict_top_k(image_path: str, model, device: str, k: int = 3):
    """
    Predict top-k classes for input image.

    Args:
        image_path (str): Path to input image
        model: Loaded Vision Transformer model
        device (str): Device to run inference on
        k (int): Number of top predictions to return

    Returns:
        list: List of (class_name, probability) tuples
    """
    if k > NUM_CLASSES:
        k = NUM_CLASSES

    transform = get_transform()

    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(img_tensor)
        probabilities = torch.softmax(output, dim=1)
        top_k_probs, top_k_indices = torch.topk(probabilities, k, dim=1)

    results = []
    for i in range(k):
        class_idx = top_k_indices[0][i].item()
        class_name = CLASSES[class_idx]
        prob = top_k_probs[0][i].item()
        results.append((class_name, prob))

    return results


def main():
    """Main inference function with command-line interface."""
    parser = argparse.ArgumentParser(description="CIFAR-10 ViT Inference")
    parser.add_argument("image_path", type=str, help="Path to input image")
    parser.add_argument("--top-k", type=int, default=1,
                        help="Number of top predictions to show (default: 1)")
    parser.add_argument("--weights", type=str, default="best_vit_cifar10.pth",
                        help="Path to model weights (default: best_vit_cifar10.pth)")

    args = parser.parse_args()

    # Validate input image
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}", file=sys.stderr)
        sys.exit(1)

    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    try:
        # Load model
        model = load_model(device, args.weights)

        # Perform prediction
        if args.top_k == 1:
            pred_class, confidence, _ = predict_single(args.image_path, model, device)
            print(f"Image: {args.image_path}")
            print(f"Predicted class: {pred_class}")
            print(f"Confidence: {confidence:.4f} ({confidence * 100:.2f}%)")
        else:
            results = predict_top_k(args.image_path, model, device, args.top_k)
            print(f"\nTop-{args.top_k} predictions for {args.image_path}:")
            for i, (class_name, prob) in enumerate(results, 1):
                print(f"{i}. {class_name}: {prob:.4f} ({prob * 100:.2f}%)")

    except Exception as e:
        print(f"Error during inference: {str(e)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()