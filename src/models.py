from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.input = nn.Linear(input_dim, 512)
        self.block = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 512),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(512, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input(self.norm(x))
        return self.output(x + self.block(x))


class CrossSE(nn.Module):
    def __init__(self, classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.text_projection = nn.Sequential(nn.Linear(1536, 512), nn.GELU(), nn.LayerNorm(512))
        self.image_projection = nn.Sequential(nn.Linear(1536, 512), nn.GELU(), nn.LayerNorm(512))
        self.text_to_image = nn.MultiheadAttention(512, 8, batch_first=True, dropout=dropout)
        self.image_to_text = nn.MultiheadAttention(512, 8, batch_first=True, dropout=dropout)
        self.modality_gate = nn.Linear(1024, 2)
        self.squeeze = nn.Sequential(nn.Linear(2048, 256), nn.GELU(), nn.Linear(256, 2048), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.LayerNorm(2048),
            nn.Dropout(dropout),
            nn.Linear(2048, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, classes),
        )

    def forward(self, text: torch.Tensor, image: torch.Tensor):
        text = self.text_projection(text)
        image = self.image_projection(image)
        text_cross, _ = self.text_to_image(text.unsqueeze(1), image.unsqueeze(1), image.unsqueeze(1))
        image_cross, _ = self.image_to_text(image.unsqueeze(1), text.unsqueeze(1), text.unsqueeze(1))
        text = text + text_cross.squeeze(1)
        image = image + image_cross.squeeze(1)
        alpha = torch.softmax(self.modality_gate(torch.cat((text, image), dim=-1)), dim=-1)
        text = text * alpha[:, :1]
        image = image * alpha[:, 1:]
        fused = torch.cat((text, image, torch.abs(text - image), text * image), dim=-1)
        fused = fused * self.squeeze(fused)
        return self.classifier(fused), alpha


class GMU(nn.Module):
    def __init__(self, classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.text_projection = nn.Sequential(nn.Linear(1536, 512), nn.GELU())
        self.image_projection = nn.Sequential(nn.Linear(1536, 512), nn.GELU())
        self.gate = nn.Sequential(nn.Linear(1024, 512), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.LayerNorm(512), nn.Dropout(dropout), nn.Linear(512, classes))

    def forward(self, text: torch.Tensor, image: torch.Tensor):
        text = self.text_projection(text)
        image = self.image_projection(image)
        gate = self.gate(torch.cat((text, image), dim=-1))
        fused = gate * text + (1 - gate) * image
        return self.classifier(fused), gate


class SmoothedFocalLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, gamma: float = 2.0, smoothing: float = 0.05):
        super().__init__()
        self.register_buffer("class_weights", class_weights)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=-1)
        target_probabilities = F.one_hot(targets, num_classes=logits.shape[-1]).to(logits.dtype)
        target_probabilities = target_probabilities * (1 - self.smoothing) + self.smoothing / logits.shape[-1]
        probabilities = log_probabilities.exp()
        focal = -(target_probabilities * (1 - probabilities).pow(self.gamma) * log_probabilities)
        per_class_weights = self.class_weights.unsqueeze(0)
        return (focal * per_class_weights).sum(dim=-1).mean()
