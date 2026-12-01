"""EEGNet-style PyTorch implementation inspired by Lawhern et al. (2018).

The starter supplies the basic convolutional pattern. This implementation uses
EEGNet-8,2 dimensions and applies weight-norm constraints after every update.
It is an adaptation, not a bit-for-bit reproduction of the authors' Keras model.
"""
import torch
from torch import nn

class EEGNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        f1, d, f2 = cfg['f1'], cfg['depth_multiplier'], cfg['f2']
        self.temporal = nn.Sequential(
            nn.Conv2d(1, f1, (1, cfg['temporal_kernel']), padding='same', bias=False),
            nn.BatchNorm2d(f1))
        self.spatial = nn.Conv2d(f1, f1*d, (cfg['channels'], 1), groups=f1, bias=False)
        self.block2 = nn.Sequential(nn.BatchNorm2d(f1*d), nn.ELU(),
                                    nn.AvgPool2d((1, 4)), nn.Dropout(cfg['dropout']))
        self.block3 = nn.Sequential(
            nn.Conv2d(f1*d, f1*d, (1, 16), padding='same', groups=f1*d, bias=False),
            nn.Conv2d(f1*d, f2, 1, bias=False), nn.BatchNorm2d(f2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(cfg['dropout']))
        self.classifier = nn.Linear(f2*(cfg['samples']//32), cfg['classes'])

    def forward(self, x):
        x = self.temporal(x)
        x = self.block2(self.spatial(x))
        x = self.block3(x)
        return self.classifier(x.flatten(1))

    @torch.no_grad()
    def constrain(self):
        for layer, maximum in ((self.spatial, 1.0), (self.classifier, 0.25)):
            w = layer.weight
            norms = w.flatten(1).norm(2, dim=1)
            scale = (maximum / norms.clamp(min=1e-8)).clamp(max=1)
            w.mul_(scale.reshape([-1] + [1]*(w.ndim-1)))

@torch.no_grad()
def predict(model, x, device='cpu', batch_size=128):
    model.eval()
    outputs = []
    for start in range(0, len(x), batch_size):
        batch = torch.as_tensor(x[start:start+batch_size], device=device).unsqueeze(1)
        outputs.append(torch.softmax(model(batch), dim=1).cpu())
    return torch.cat(outputs).numpy()
