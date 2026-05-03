# dataset.py

import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from utils import extract_mfcc, load_sensor_sequence

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

class WildlifeDataset(Dataset):
    def __init__(self, image_dir, audio_dir, sensor_csv):
        self.data = []
        self.labels = []

        for label, cls in enumerate(["animal", "poacher"]):
            class_path = os.path.join(image_dir, cls)

            for img in os.listdir(class_path):
                img_path = os.path.join(class_path, img)
                audio_path = os.path.join(audio_dir, cls, img.replace(".jpg", ".wav"))

                self.data.append((img_path, audio_path))
                self.labels.append(label)

        try:
            self.sensor_df = pd.read_csv(sensor_csv)
        except pd.errors.EmptyDataError:
            self.sensor_df = pd.DataFrame()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, audio_path = self.data[idx]
        label = self.labels[idx]

        # Image
        image = Image.open(img_path).convert("RGB")
        image = transform(image)

        # Audio
        if os.path.exists(audio_path):
            audio = extract_mfcc(audio_path)
        else:
            audio = torch.zeros((100, 40))

        # Sensor
        sensor = load_sensor_sequence()

        return image, audio, sensor, torch.tensor(label, dtype=torch.float32)