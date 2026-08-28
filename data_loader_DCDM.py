from torchvision import datasets, transforms
import torch
import os
from torch.utils.data import ConcatDataset, random_split

def load_training_concat(root_path, dir_list, batch_size, kwargs):
    transform = transforms.Compose([
         transforms.Resize([256, 256]),
         transforms.RandomCrop(224),
         transforms.RandomHorizontalFlip(),
         transforms.ToTensor()
    ])
    dataset_list = []
    for folder in dir_list:
        folder_path = os.path.join(root_path, folder)
        dataset = datasets.ImageFolder(root=folder_path, transform=transform)
        dataset_list.append(dataset)
    full_dataset = ConcatDataset(dataset_list)
    train_loader = torch.utils.data.DataLoader(full_dataset, batch_size=batch_size,
                                               shuffle=True, drop_last=True, **kwargs)
    return full_dataset, train_loader

def split_dataset(dataset, test_ratio=0.2):
    total_size = len(dataset)
    test_size = int(total_size * test_ratio)
    train_size = total_size - test_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    return train_dataset, test_dataset

