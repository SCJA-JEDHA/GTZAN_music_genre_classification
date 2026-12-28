# Classe du modèle CNN pour la classification des genres musicaux
import torch
from torch import nn

class CNN_AudioSpectralV2(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # BLOC CONV (FEATURES)
        self.features = nn.Sequential(
            # CONV1
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # FLATTEN
        self.flatten_size = 256 * 8 * 16
        # CLASSIFIER
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # FCL1
            nn.Linear(self.flatten_size, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            # FCL2
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            # FCL FINALE
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
    

class CNN_AudioSpectralV3(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # BLOC CONV (FEATURES)
        self.features = nn.Sequential(
            # CONV1
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # MEAN ON THE TIME DIMENSION
        self.pool = nn.AdaptiveAvgPool2d((8, 1))
        # FLATTEN
        self.flatten_size = 256 * 8
        # CLASSIFIER
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # FCL1
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            # FCL FINALE
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class CNN_AudioSpectralV4(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # BLOC CONV (FEATURES)
        self.features = nn.Sequential(
            # CONV1
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # CONV3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # MEAN ON THE TIME DIMENSION
        self.pool = nn.AdaptiveAvgPool2d((8, 4))
        # FLATTEN
        self.flatten_size = 256 * 8 * 4
        # CLASSIFIER
        self.classifier = nn.Sequential(
            nn.Flatten(),
            # FCL1
            nn.Linear(self.flatten_size, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            # FCL FINALE
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)