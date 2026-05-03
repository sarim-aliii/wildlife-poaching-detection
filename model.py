import torch
import torch.nn as nn
import torchvision.models as models

class MultimodalPoachingDetector(nn.Module):
    def __init__(self):
        super().__init__()
        
        # 1. Image Branch: Lightweight MobileNetV2 for Edge computing constraints
        self.image_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        # Freeze early layers to prevent overfitting on small datasets
        for param in self.image_model.parameters():
            param.requires_grad = False
        self.image_model.classifier[1] = nn.Linear(self.image_model.last_channel, 128)

        # 2. Audio Branch: LSTM for sequential acoustic signals
        self.audio_lstm = nn.LSTM(input_size=40, hidden_size=64, batch_first=True)
        self.audio_fc = nn.Linear(64, 32)

        # 3. Sensor Branch: LSTM for time-series motion/telemetry
        self.sensor_lstm = nn.LSTM(input_size=5, hidden_size=32, batch_first=True)
        self.sensor_fc = nn.Linear(32, 16)

        # 4. Fusion Layer: Combines Image (128) + Audio (32) + Sensor (16)
        self.fusion_fc1 = nn.Linear(128 + 32 + 16, 64)
        self.fusion_fc2 = nn.Linear(64, 1) # Binary Output
        self.sigmoid = nn.Sigmoid()

    def forward(self, image, audio, sensor):
        # Extract Image Features
        img_features = self.image_model(image)

        # Extract Audio Features
        _, (h_n_audio, _) = self.audio_lstm(audio)
        audio_features = torch.relu(self.audio_fc(h_n_audio[-1]))

        # Extract Sensor Features
        _, (h_n_sensor, _) = self.sensor_lstm(sensor)
        sensor_features = torch.relu(self.sensor_fc(h_n_sensor[-1]))

        # Concatenate and Fuse
        fused = torch.cat((img_features, audio_features, sensor_features), dim=1)
        x = torch.relu(self.fusion_fc1(fused))
        x = self.fusion_fc2(x)
        
        return self.sigmoid(x)