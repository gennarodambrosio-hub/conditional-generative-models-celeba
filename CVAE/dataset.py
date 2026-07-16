from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import torch

import config


class CelebAAttributes(Dataset):
    """
    Wrapper per CelebA che restituisce le immagini e il vettore binario
    [male, smiling, young] (0/1).
    """

    def __init__(self, root: str, transform, attr_indices):
        super().__init__()
        self.dataset = datasets.CelebA(
            root=root,
            split="all",
            target_type="attr",
            transform=transform,
            download=False,
        )
        self.attr_indices = attr_indices

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, attrs = self.dataset[index]  
        attrs = attrs[self.attr_indices]
        attrs = (attrs > 0).float()  # CelebA usa {-1, +1}; qui in {0,1}
        return image, attrs


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),  # valori in [0,1]
    ])


def get_train_dataloader():
    transform = get_train_transform()

    attr_indices = [
        config.ATTR_INDICES["male"],
        config.ATTR_INDICES["smiling"],
        config.ATTR_INDICES["young"],
    ]

    dataset = CelebAAttributes(
        root=config.DATA_ROOT,
        transform=transform,
        attr_indices=attr_indices,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True, # accelera il trasferimento CPU -> GPU
    )
    return dataloader, dataset
