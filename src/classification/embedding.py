import torch
import torch.nn.functional as F


@torch.no_grad()
def collect_embeddings(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    embeddings, targets = [], []
    for images, labels in loader:
        embeddings.append(model.embed(images.to(device)).cpu())
        targets.append(labels)
    return torch.cat(embeddings), torch.cat(targets)


def class_centroids(embeddings: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    sums = torch.zeros(num_classes, embeddings.size(1)).index_add_(0, targets, embeddings)
    return F.normalize(sums, dim=1)


def fit_scale(cosines: torch.Tensor, targets: torch.Tensor) -> float:
    candidates = torch.linspace(1.0, 200.0, 400)
    losses = torch.stack([F.cross_entropy(s * cosines, targets) for s in candidates])
    return float(candidates[losses.argmin()])


@torch.no_grad()
def calibrate(model, train_loader, val_loader, device, recompute_prototypes: bool):
    if recompute_prototypes:
        embeddings, targets = collect_embeddings(model, train_loader, device)
        centroids = class_centroids(embeddings, targets, model.prototypes.size(0))
        model.prototypes.copy_(centroids.to(device))

    embeddings, targets = collect_embeddings(model, val_loader, device)
    cosines = embeddings @ F.normalize(model.prototypes.detach().cpu(), dim=1).T
    scale = fit_scale(cosines, targets)
    model.scale.fill_(scale)
    logits = scale * cosines
    return F.cross_entropy(logits, targets).item(), logits.softmax(dim=1).numpy(), targets.numpy()