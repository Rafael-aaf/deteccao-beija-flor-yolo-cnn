import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_distances(embeddings: torch.Tensor) -> torch.Tensor:
    diff = embeddings[:, None, :] - embeddings[None, :, :]
    return (diff.pow(2).sum(dim=-1) + 1e-12).sqrt()


def triplet_loss(embeddings: torch.Tensor, targets: torch.Tensor, margin: float, hardest: bool) -> torch.Tensor:
    dist = pairwise_distances(embeddings)
    same = targets[:, None] == targets[None, :]
    eye = torch.eye(len(targets), dtype=torch.bool, device=embeddings.device)
    positive, negative = same & ~eye, ~same

    if hardest:
        hardest_pos = (dist * positive).max(dim=1).values
        hardest_neg = dist.masked_fill(~negative, float("inf")).min(dim=1).values
        return F.relu(hardest_pos - hardest_neg + margin).mean()

    losses = F.relu(dist[:, :, None] - dist[:, None, :] + margin)
    losses = losses * (positive[:, :, None] & negative[:, None, :])
    active = (losses > 0).sum().clamp(min=1)
    return losses.sum() / active


class CrossEntropyObjective:
    def __init__(self, criterion: nn.Module):
        self.criterion = criterion

    def __call__(self, model, images, targets):
        logits = model(images)
        return self.criterion(logits, targets), (logits.argmax(dim=1) == targets).sum().item()


class TripletObjective:
    def __init__(self, margin: float, hardest: bool):
        self.margin = margin
        self.hardest = hardest

    def __call__(self, model, images, targets):
        loss = triplet_loss(model.embed(images), targets, self.margin, self.hardest)
        return loss, float("nan")


class ArcFaceObjective:
    def __init__(self, scale: float, margin: float, criterion: nn.Module):
        self.scale = scale
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.linear_penalty = math.sin(math.pi - margin) * margin
        self.criterion = criterion

    def __call__(self, model, images, targets):
        cos = model.embed(images) @ F.normalize(model.prototypes, dim=1).T
        sin = (1.0 - cos.pow(2)).clamp(min=1e-7).sqrt()
        with_margin = cos * self.cos_m - sin * self.sin_m
        with_margin = torch.where(cos > self.threshold, with_margin, cos - self.linear_penalty)
        is_target = F.one_hot(targets, cos.size(1)).bool()
        logits = self.scale * torch.where(is_target, with_margin, cos)
        return self.criterion(logits, targets), (cos.argmax(dim=1) == targets).sum().item()