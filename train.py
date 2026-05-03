import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import WildlifeDataset
from model import MultimodalPoachingDetector
import config

def train_model():
    print("Initializing Training Pipeline on Small Dataset...")
    
    # Load data using PyTorch DataLoader
    dataset = WildlifeDataset(config.IMAGE_DIR, config.AUDIO_DIR, config.SENSOR_CSV)
    dataloader = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)
    
    # Initialize Model, Loss function, and Optimizer
    model = MultimodalPoachingDetector().to(config.DEVICE)
    criterion = nn.BCELoss() # Binary Cross-Entropy Loss for 0/1 classification
    optimizer = optim.Adam(model.parameters(), lr=config.LR)
    
    print("Starting rapid training loop...\n")
    model.train()
    
    # Train for 15 epochs to ensure it learns the small dataset perfectly
    for epoch in range(15): 
        total_loss = 0
        for images, audios, sensors, labels in dataloader:
            images = images.to(config.DEVICE)
            audios = audios.to(config.DEVICE)
            sensors = sensors.to(config.DEVICE)
            labels = labels.to(config.DEVICE)
            
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(images, audios, sensors).squeeze()
            
            # Calculate loss and update weights
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/15 - Loss: {total_loss/len(dataloader):.4f}")
        
    # Save the newly trained weights
    torch.save(model.state_dict(), 'model.pth')
    print("\nTraining complete! Successfully saved optimized weights to model.pth")

if __name__ == "__main__":
    train_model()