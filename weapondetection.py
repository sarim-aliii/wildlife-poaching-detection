# %% [code] {"execution":{"iopub.status.busy":"2025-04-24T20:03:56.313656Z","iopub.execute_input":"2025-04-24T20:03:56.313841Z","iopub.status.idle":"2025-04-24T20:03:56.319024Z","shell.execute_reply.started":"2025-04-24T20:03:56.313822Z","shell.execute_reply":"2025-04-24T20:03:56.318275Z"}}
yaml_content = """train: /kaggle/input/weapon-detection-test/weapon_detection/train/images
val: /kaggle/input/weapon-detection-test/weapon_detection/val/images

nc: 9
names: ['Automatic Rifle', 'Bazooka', 'Grenade Launcher', 'Handgun', 'Knife', 'Shotgun', 'SMG', 'Sniper', 'Sword']
"""

with open("data.yaml", "w") as file:
    file.write(yaml_content)

print("data.yaml file saved successfully in /kaggle/working directory!")


# %% [code] {"execution":{"iopub.status.busy":"2025-04-24T20:03:56.319832Z","iopub.execute_input":"2025-04-24T20:03:56.320043Z","iopub.status.idle":"2025-04-24T20:15:17.335343Z","shell.execute_reply.started":"2025-04-24T20:03:56.320025Z","shell.execute_reply":"2025-04-24T20:15:17.334212Z"}}
# Install ultralytics (includes YOLOv8)
!pip install ultralytics

# Verify installation
from ultralytics import YOLO

# Train YOLOv8 model
!yolo task=detect mode=train model=yolov8s.pt data=data.yaml epochs=50


# %% [code] {"execution":{"iopub.status.busy":"2025-04-24T20:15:17.336647Z","iopub.execute_input":"2025-04-24T20:15:17.337400Z","iopub.status.idle":"2025-04-24T20:15:17.341313Z","shell.execute_reply.started":"2025-04-24T20:15:17.337370Z","shell.execute_reply":"2025-04-24T20:15:17.340502Z"}}
import torch
import PIL

# %% [code] {"execution":{"iopub.status.busy":"2025-04-24T20:15:17.342961Z","iopub.execute_input":"2025-04-24T20:15:17.343192Z","iopub.status.idle":"2025-04-24T20:15:20.719403Z","shell.execute_reply.started":"2025-04-24T20:15:17.343171Z","shell.execute_reply":"2025-04-24T20:15:20.718540Z"}}
from ultralytics import YOLO

# Load YOLOv8 model correctly
model = YOLO('/kaggle/working/runs/detect/train/weights/best.pt')

# List of image paths
image_paths = [
    "/kaggle/input/weapon-detection-test/test/test/weaponsgta5.gif",
    "/kaggle/input/weapon-detection-test/test/test/army.jpg",
    "/kaggle/input/weapon-detection-test/test/test/giphy.gif",
    "/kaggle/input/weapon-detection-test/test/test/terrorists2.jpg",
    "/kaggle/input/weapon-detection-test/test/test/terrorists.jpg",
    "/kaggle/input/weapon-detection-test/test/test/weapons2.jpg",    
    "/kaggle/input/weapon-detection-test/test/test/weapons.jpg",
]

# Run inference and display results
for img_path in image_paths:
    results = model(img_path)  # Run inference
    for result in results:
        result.show()  # Display the image with detections