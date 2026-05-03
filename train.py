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

if __name__ == "__main__":
    from torch.utils.data import DataLoader
    from dataset import WildlifeDataset
    import config

    # Initialize Dataset and DataLoader
    print("Loading dataset...")
    try:
        dataset = WildlifeDataset(config.IMAGE_DIR, config.AUDIO_DIR, config.SENSOR_CSV)
        print(f"Found {len(dataset)} samples.")
        if len(dataset) == 0:
            print("No data found! Please add images to the input/widlife-images/train/ directories.")
            exit()
        dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        exit()

    # Initialize Model, Loss, Optimizer
    print("Initializing model...")
    model = FusionModel().to(config.DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LR)

    print("Starting training...")
    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        for i, (img, aud, sen, label) in enumerate(dataloader):
            img = img.to(config.DEVICE)
            aud = aud.to(config.DEVICE)
            sen = sen.to(config.DEVICE)
            label = label.to(config.DEVICE).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(img, aud, sen)
            loss = criterion(outputs, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            print(f"Epoch [{epoch+1}/{config.EPOCHS}], Step [{i+1}/{len(dataloader)}], Loss: {loss.item():.4f}")
        
        print(f"Epoch [{epoch+1}/{config.EPOCHS}] completed. Average Loss: {total_loss / len(dataloader):.4f}")

    print("Training finished!")
    torch.save(model.state_dict(), "model.pth")
    print("Model saved to model.pth")