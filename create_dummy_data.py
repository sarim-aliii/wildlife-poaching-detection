from PIL import Image
import os

os.makedirs('input/widlife-images/train/animal', exist_ok=True)
os.makedirs('input/widlife-images/train/poacher', exist_ok=True)

img = Image.new('RGB', (224, 224), color = 'red')
img.save('input/widlife-images/train/animal/animal1.jpg')
img.save('input/widlife-images/train/animal/animal2.jpg')

img2 = Image.new('RGB', (224, 224), color = 'blue')
img2.save('input/widlife-images/train/poacher/poacher1.jpg')
img2.save('input/widlife-images/train/poacher/poacher2.jpg')
