from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import torch
import config


class CelebAAttributes(Dataset):
    def __init__(self, root, transform, attr_indices):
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

    def __getitem__(self, idx):
        img, attrs = self.dataset[idx]
        attrs = attrs[self.attr_indices]
        attrs = (attrs > 0).float()
        return img, attrs


def get_dataloader():
    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    attr_idx = [
        config.ATTR_INDICES["male"],
        config.ATTR_INDICES["smiling"],
        config.ATTR_INDICES["young"],
    ]

    dataset = CelebAAttributes(
        root=config.DATA_ROOT,
        transform=transform,
        attr_indices=attr_idx,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    return loader, dataset
