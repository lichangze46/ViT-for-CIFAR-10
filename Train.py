from ViT import VisionTransformer
from Data_Loader import get_cifar10_dataloaders
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


def train_cifar10(
        root="./cifar-10_dataset",
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_features=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.1,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        epochs=50,
        batch_size=128,
        num_workers=4,
        lr=5e-4,
        weight_decay=0.01,
        device=None,
        save_dir="./results"
):
    """
    Train Vision Transformer on CIFAR-10 dataset.

    Args:
        root (str): Root directory of CIFAR-10 dataset
        img_size (int): Input image size (default: 32)
        patch_size (int): Patch size for ViT (default: 4)
        in_channels (int): Number of input channels (default: 3)
        num_features (int): Embedding dimension (default: 384)
        depth (int): Number of transformer blocks (default: 12)
        num_heads (int): Number of attention heads (default: 6)
        mlp_ratio (float): MLP hidden dimension ratio (default: 4.0)
        qkv_bias (bool): Whether to use bias in QKV projections (default: True)
        drop_rate (float): Dropout rate (default: 0.1)
        attn_drop_rate (float): Attention dropout rate (default: 0.0)
        drop_path_rate (float): Stochastic depth rate (default: 0.1)
        epochs (int): Number of training epochs (default: 50)
        batch_size (int): Batch size for training (default: 128)
        num_workers (int): Number of data loading workers (default: 4)
        lr (float): Initial learning rate (default: 5e-4)
        weight_decay (float): Weight decay for optimizer (default: 0.01)
        device (str, optional): Device to use ('cuda' or 'cpu')
        save_dir (str): Directory to save results and best model

    Returns:
        tuple: (trained_model, best_accuracy)
    """
    # Set device
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create save directory
    os.makedirs(save_dir, exist_ok=True)

    # Load data
    train_loader, test_loader = get_cifar10_dataloaders(root, batch_size, num_workers, img_size)
    num_classes = 10  # CIFAR-10 has 10 classes
    input_shape = (img_size, img_size)

    # Initialize model
    model = VisionTransformer(
        img_size=input_shape,
        patch_size=patch_size,
        in_chans=in_channels,
        num_classes=num_classes,
        embed_dim=num_features,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        qkv_bias=qkv_bias,
        drop_rate=drop_rate,
        attn_drop_rate=attn_drop_rate,
        drop_path_rate=drop_path_rate,
        norm_layer=nn.LayerNorm,
        act_layer=nn.GELU
    ).to(device)

    # Print model parameters count
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Training metrics
    best_acc = 0.0
    train_loss_list, test_loss_list = [], []
    train_acc_list, test_acc_list = [], []

    # Training loop
    for epoch in range(epochs):
        # Training phase
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

            # Update progress bar
            current_acc = 100. * correct / total
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{current_acc:.2f}%'
            })

        train_loss = total_loss / total
        train_acc = correct / total
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc)

        # Validation phase
        model.eval()
        test_loss, test_correct, test_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                test_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                test_correct += preds.eq(labels).sum().item()
                test_total += labels.size(0)

        test_loss = test_loss / test_total
        test_acc = test_correct / test_total
        test_loss_list.append(test_loss)
        test_acc_list.append(test_acc)

        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Print epoch results
        print(f"Epoch {epoch + 1}: "
              f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
              f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.4f}, "
              f"LR={current_lr:.6f}")

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_path = os.path.join(save_dir, "best_vit.pth")
            torch.save(model.state_dict(), best_model_path)
            print(f"Saved best model with test accuracy: {best_acc:.4f}")

    # Plot training curves
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_loss_list, label="Train Loss")
    plt.plot(test_loss_list, label="Test Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.subplot(1, 2, 2)
    plt.plot(train_acc_list, label="Train Accuracy")
    plt.plot(test_acc_list, label="Test Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "cifar10_training_curves.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"Training completed! Best test accuracy: {best_acc:.4f}")
    return model, best_acc


if __name__ == "__main__":
    # Train the model
    model, best_accuracy = train_cifar10()