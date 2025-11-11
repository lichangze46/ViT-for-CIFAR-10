import os
import pickle
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class CIFAR10Dataset(Dataset):
    """Custom CIFAR-10 dataset class that loads data from raw binary files."""

    def __init__(self, root, train=True, transform=None, target_transform=None):
        """
        Initialize CIFAR-10 dataset.

        Args:
            root (str): Root directory containing CIFAR-10 binary files
            train (bool): If True, loads training data; otherwise loads test data
            transform (callable, optional): Transform to apply to images
            target_transform (callable, optional): Transform to apply to targets
        """
        super().__init__()
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        # CIFAR-10 class names in official order
        self.classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                        'dog', 'frog', 'horse', 'ship', 'truck']
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        self.data = []
        self.targets = []

        # Load training data (5 batches)
        if self.train:
            for i in range(1, 6):
                batch_file = os.path.join(root, f'data_batch_{i}')
                if not os.path.exists(batch_file):
                    raise FileNotFoundError(f"Training batch file not found: {batch_file}")

                with open(batch_file, 'rb') as f:
                    batch_data = pickle.load(f, encoding='bytes')
                    self.data.append(batch_data[b'data'])
                    self.targets.extend(batch_data[b'labels'])
            self.data = np.vstack(self.data)
        else:
            # Load test data (1 batch)
            test_file = os.path.join(root, 'test_batch')
            if not os.path.exists(test_file):
                raise FileNotFoundError(f"Test batch file not found: {test_file}")

            with open(test_file, 'rb') as f:
                test_data = pickle.load(f, encoding='bytes')
                self.data = test_data[b'data']
                self.targets = test_data[b'labels']

        # Reshape data to image format: (N, 3, 32, 32) -> (N, 32, 32, 3)
        self.data = self.data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

        print(f"Loaded {len(self.data)} CIFAR-10 images for {'training' if train else 'testing'} "
              f"across {len(self.classes)} classes")

    def __len__(self):
        """Return the total number of samples."""
        return len(self.data)

    def __getitem__(self, index):
        """
        Get sample at given index.

        Args:
            index (int): Index of sample to retrieve

        Returns:
            tuple: (image, target) where image is PIL Image and target is class index
        """
        img = self.data[index]
        target = self.targets[index]

        # Convert numpy array to PIL Image
        img = Image.fromarray(img)

        # Apply transforms if provided
        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target


def get_cifar10_dataloaders(root, batch_size, num_workers=4, img_size=32):
    """
    Create CIFAR-10 train and test dataloaders with appropriate transforms.

    Args:
        root (str): Root directory containing CIFAR-10 dataset
        batch_size (int): Batch size for dataloaders
        num_workers (int): Number of subprocesses for data loading
        img_size (int): Target image size for resizing (default: 32)

    Returns:
        tuple: (train_loader, test_loader)
    """
    # Training transforms with data augmentation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        )
    ])

    # Test transforms (no augmentation)
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2470, 0.2435, 0.2616]
        )
    ])

    # Create datasets
    train_dataset = CIFAR10Dataset(
        root=root,
        train=True,
        transform=train_transform
    )

    test_dataset = CIFAR10Dataset(
        root=root,
        train=False,
        transform=test_transform
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop last incomplete batch for consistent training
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader
