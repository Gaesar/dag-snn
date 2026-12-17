"""CIFAR-100 split into task-incremental tasks (5, 10 or 20 steps).

Task ``t`` holds classes ``[t * c, (t + 1) * c)`` with ``c = 100 / steps``.  Every sample is
returned as ``(image, local_label, task)`` where ``local_label`` is the class index inside
the task (the classifier of a task only has ``c`` outputs).
"""
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2761)


class FakeDataset(Dataset):
    """Random images with CIFAR-100 class labels, for tests and smoke runs without the dataset."""

    def __init__(self, n_classes, per_class, seed=0):
        generator = torch.Generator().manual_seed(seed)
        count = n_classes * per_class
        images = torch.rand(count, 3, 32, 32, generator=generator)
        mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
        self.images = (images - mean) / std
        self.targets = torch.arange(n_classes).repeat_interleave(per_class).tolist()

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.images[index], self.targets[index]


class TaskTagged(Dataset):
    """Adds the task id to every sample and renumbers the labels inside the task."""

    def __init__(self, base, task, label_offset):
        self.base = base
        self.task = task
        self.label_offset = label_offset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        return image, label - self.label_offset, self.task


def build_tasks(cfg):
    """Returns the train / test datasets of every task and the number of classes per task."""
    if 100 % cfg.steps:
        raise ValueError("--steps must divide 100 (5, 10, 20, ...), got %d" % cfg.steps)
    per_task = 100 // cfg.steps
    if cfg.fake_data:
        train_set = FakeDataset(100, max(cfg.train_limit, 1), seed=cfg.seed)
        test_set = FakeDataset(100, max(cfg.test_limit, 1), seed=cfg.seed + 1)
    else:
        normalize = transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD)
        train_set = datasets.CIFAR100(cfg.data_root, train=True, download=True, transform=transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ]))
        test_set = datasets.CIFAR100(cfg.data_root, train=False, download=True, transform=transforms.Compose([
            transforms.ToTensor(),
            normalize,
        ]))

    train_sets, test_sets = [], []
    for task in range(cfg.steps):
        low, high = task * per_task, (task + 1) * per_task
        train_indices = [i for i, y in enumerate(train_set.targets) if low <= y < high]
        test_indices = [i for i, y in enumerate(test_set.targets) if low <= y < high]
        if not train_indices or not test_indices:
            raise RuntimeError("task %d has no data (classes %d-%d)" % (task, low, high))
        if cfg.train_limit:
            train_indices = train_indices[:cfg.train_limit]
        if cfg.test_limit:
            test_indices = test_indices[:cfg.test_limit]
        train_sets.append(TaskTagged(Subset(train_set, train_indices), task, low))
        test_sets.append(TaskTagged(Subset(test_set, test_indices), task, low))
    return {"train_sets": train_sets, "test_sets": test_sets, "per_task": per_task}


def make_train_loader(dataset, cfg, pin_memory, mixed_tasks=False):
    """Training loader.  Workers stay alive for the lifetime of the loader (``persistent_workers``)."""
    workers = max(0, cfg.workers)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=workers,
                      pin_memory=pin_memory, drop_last=False, persistent_workers=workers > 0)


def make_test_loader(dataset, cfg, pin_memory):
    return DataLoader(dataset, batch_size=cfg.eval_batch_size, shuffle=False, num_workers=0,
                      pin_memory=pin_memory)


def stop_loader(loader):
    """End the worker processes of a loader before it goes out of scope.

    With ``persistent_workers`` the workers stay alive as long as the loader object exists.
    They are stopped here explicitly instead of relying on the garbage collector, so a
    finished task does not leave processes behind on the server.
    """
    shutdown = getattr(getattr(loader, "_iterator", None), "_shutdown_workers", None)
    if callable(shutdown):
        shutdown()
