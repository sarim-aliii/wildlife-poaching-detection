import os
import pandas as pd
import numpy as np
from PIL import Image
from datetime import datetime, timedelta

print("Generating dummy datasets for presentation...")

# 1. Create Directories
os.makedirs('input/widlife-images/train/animal', exist_ok=True)
os.makedirs('input/widlife-images/train/poacher', exist_ok=True)
os.makedirs('input/sensor-data', exist_ok=True)

# 2. Generate Dummy Images (Camera Trap Simulation)
img = Image.new('RGB', (224, 224), color='red')
img.save('input/widlife-images/train/animal/animal1.jpg')
img.save('input/widlife-images/train/animal/animal2.jpg')

img2 = Image.new('RGB', (224, 224), color='blue')
img2.save('input/widlife-images/train/poacher/poacher1.jpg')
img2.save('input/widlife-images/train/poacher/poacher2.jpg')
print("- Images generated.")

# 3. Generate Dummy Sensor CSVs (Telemetry Simulation)
def create_sensor_csv(filepath, num_rows):
    # Simulating data as described in the AAT report: Motion, IR, etc.
    start_time = datetime.now()
    
    data = {
        "timestamp": [(start_time - timedelta(minutes=15 * i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(num_rows)],
        "node_id": np.random.choice(["NODE_01", "NODE_02", "NODE_03"], size=num_rows),
        "motion_intensity": np.round(np.random.uniform(0.0, 1.0, size=num_rows), 2),
        "ir_heat_signature_c": np.round(np.random.uniform(20.0, 37.5, size=num_rows), 1), # Body heat simulation
        "audio_db": np.round(np.random.uniform(30.0, 110.0, size=num_rows), 1), # Ambient vs Gunshot
        "battery_pct": np.random.randint(40, 100, size=num_rows)
    }
    
    df = pd.DataFrame(data)
    df.to_csv(filepath, index=False)

create_sensor_csv('input/sensor-data/train.csv', num_rows=20)
create_sensor_csv('input/sensor-data/val.csv', num_rows=5)
print("- Sensor CSVs populated.")

print("Dummy data generation complete!")