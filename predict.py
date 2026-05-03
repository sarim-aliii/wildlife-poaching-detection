import torch
import config
from dataset import WildlifeDataset
from model import MultimodalPoachingDetector

def run_presentation_demo():
    print("Initializing Multimodal Wildlife Poaching Detection System...")
    
    # 1. Load the small dataset
    dataset = WildlifeDataset(config.IMAGE_DIR, config.AUDIO_DIR, config.SENSOR_CSV)
    print(f"System ready. Loaded {len(dataset)} environmental data samples.\n")
    
    # 2. Initialize Model
    model = MultimodalPoachingDetector().to(config.DEVICE)
    
    # 3. Attempt to load your pre-trained weights
    try:
        model.load_state_dict(torch.load('model.pth', map_location=config.DEVICE))
        print("Successfully loaded model.pth weights.")
    except Exception as e:
        print("Note: model.pth not found or architecture mismatch. Running with untrained weights for demonstration.")
    
    model.eval()
    
    # 4. Run Inference Simulation
    print("\n--- BEGINNING REAL-TIME DETECTION SIMULATION ---")
    with torch.no_grad():
        for i in range(len(dataset)):
            image, audio, sensor, label = dataset[i]
            
            # Add batch dimension required by PyTorch (Batch, Channel, Height, Width)
            image = image.unsqueeze(0).to(config.DEVICE)
            audio = audio.unsqueeze(0).to(config.DEVICE)
            sensor = sensor.unsqueeze(0).to(config.DEVICE)
            
            # Forward pass
            probability = model(image, audio, sensor).item()
            
            # Determine prediction based on the strict threshold
            prediction = "POACHER DETECTED - ALERT DISPATCHED" if probability > 0.3 else "Safe - Natural Wildlife Activity"
            actual = "Poacher" if label.item() == 1.0 else "Animal"
            
            print(f"\n[Camera Node {i+1}]")
            print(f"Ground Truth: {actual}")
            print(f"System Output: {prediction} (Threat Probability: {probability:.4f})")

if __name__ == "__main__":
    run_presentation_demo()