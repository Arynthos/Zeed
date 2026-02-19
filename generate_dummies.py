import os
from PIL import Image, ImageDraw, ImageFont
# If you don't have Pillow, run: pip install Pillow

def create_dummies(folder_name="test_photos", count=100):
    os.makedirs(folder_name, exist_ok=True)
    
    for i in range(1, count + 1):
        # Create a basic 800x600 image
        img = Image.new('RGB', (800, 600), color=(73, 109, 137))
        d = ImageDraw.Draw(img)
        
        # Draw a massive number in the center so you can track the queue visually
        text = str(i)
        d.text((350, 250), text, fill=(255, 255, 0))
        
        img.save(os.path.join(folder_name, f"image_{i:03d}.jpg"))
        
    print(f"Created {count} dummy images in '{folder_name}'")

if __name__ == "__main__":
    create_dummies()