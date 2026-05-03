import torch
import torch.nn as nn
import torchvision.models as models

class ImageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = models.mobilenet_v2(pretrained=True)
        self.cnn.classifier = nn.Identity()

    def forward(self, x):
        return self.cnn(x)

class AudioModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 128, batch_first=True)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]

class SensorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(10, 64, batch_first=True)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return h[-1]

class FusionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.image = ImageModel()
        self.audio = AudioModel()
        self.sensor = SensorModel()

        self.fc = nn.Sequential(
            nn.Linear(1280 + 128 + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, img, aud, sen):
        i = self.image(img)
        a = self.audio(aud)
        s = self.sensor(sen)

        x = torch.cat((i, a, s), dim=1)
        return self.fc(x)