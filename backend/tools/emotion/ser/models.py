from torch import nn

from . import LABELS


class MelCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = [nn.AvgPool2d((1, 3))]
        c = 1
        for out in (16, 32, 64):
            layers += [
                nn.Conv2d(c, out, 3, stride=(2, 1) if c == 1 else 1, padding=1),
                nn.BatchNorm2d(out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            ]
            c = out
        self.net = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(64 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, len(LABELS)),
        )

    def forward(self, x, n=None):
        return self.net(x)
