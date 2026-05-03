import librosa
import numpy as np
import torch

def extract_mfcc(file_path, max_len=100):
    y, sr = librosa.load(file_path, sr=22050)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc = mfcc.T

    if len(mfcc) < max_len:
        pad = np.zeros((max_len - len(mfcc), 40))
        mfcc = np.vstack((mfcc, pad))
    else:
        mfcc = mfcc[:max_len]

    return torch.tensor(mfcc, dtype=torch.float32)


def load_sensor_sequence(seq_len=50, num_features=10):
    data = np.random.rand(seq_len, num_features)
    return torch.tensor(data, dtype=torch.float32)