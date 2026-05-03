IMAGE_SIZE = 224
BATCH_SIZE = 2
EPOCHS = 3
LR = 0.001

IMAGE_DIR = "input/widlife-images/train"
AUDIO_DIR = "input/audio-data/train"
SENSOR_CSV = "input/sensor-data/train.csv"

import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"