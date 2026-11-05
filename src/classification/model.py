import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

HEADS = {
    "efficientnet_b0": "classifier.1",
    "resnet50": "fc",
    "convnext_tiny": "classifier.2",
}


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.get_model(arch, weights="DEFAULT" if pretrained else None)
    parent_name, _, attr = HEADS[arch].rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    old = getattr(parent, attr)
    setattr(parent, attr, nn.Linear(old.in_features, num_classes))
    return model

class EmbeddingModel(nn.Module):
    def __init__(self, arch: str, embed_dim: int, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.backbone = build_model(arch, embed_dim, pretrained)
        self.prototypes = nn.Parameter(torch.randn(num_classes, embed_dim) * 0.01)
        self.register_buffer("scale", torch.tensor(1.0))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.backbone(x), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * self.embed(x) @ F.normalize(self.prototypes, dim=1).T


def build_classifier(arch: str, num_classes: int, method: str = "ce", embed_dim: int = 0, pretrained: bool = True) -> nn.Module:
    if method == "ce":
        return build_model(arch, num_classes, pretrained)
    return EmbeddingModel(arch, embed_dim, num_classes, pretrained)


def split_parameters(model: nn.Module, arch: str) -> tuple[list, list]:
    prefix = f"{HEADS[arch]}."
    backbone, head = [], []
    for name, param in model.named_parameters():
        name = name.removeprefix("backbone.")
        (head if name.startswith(prefix) or name == "prototypes" else backbone).append(param)
    return backbone, head


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    backbone, _ = split_parameters(model, arch)
    for param in backbone:
        param.requires_grad = trainable