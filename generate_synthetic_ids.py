
import os
import random
from PIL import Image, ImageDraw, ImageFont

BASE = os.path.dirname(os.path.abspath(__file__))

OUTPUT = os.path.join(
    BASE, "dataset", "identity_documents", "synthetic"
)

os.makedirs(OUTPUT, exist_ok=True)

names = [
    "Arun Kumar", "Ravi Sharma", "Priya Rao",
    "Ananya Kumar", "Kiran Gowda", "Sneha Patel",
    "Rahul Verma", "Meena Reddy", "Ajay Kumar",
    "Divya Nair"
]

def get_font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()

for i in range(100):
    image = Image.new("RGB", (900, 560), "#f1f3f5")
    draw = ImageDraw.Draw(image)

    # Card heading
    draw.rectangle((0, 0, 900, 100), fill="#243b64")
    draw.text((35, 25), "FICTIONAL IDENTITY CARD",
              fill="white", font=get_font(34))

    # Fictional details
    name = random.choice(names)
    sample_id = f"SAMPLE-{i + 1:04d}"
    age = random.randint(18, 65)

    draw.text((45, 150), f"Name: {name}",
              fill="black", font=get_font(32))
    draw.text((45, 220), f"Sample ID: {sample_id}",
              fill="black", font=get_font(28))
    draw.text((45, 280), f"Age: {age}",
              fill="black", font=get_font(28))
    draw.text((45, 340), "Status: FICTIONAL SAMPLE",
              fill="black", font=get_font(25))

    # Visible watermark
    draw.rectangle((0, 450, 900, 560), fill="#b22222")
    draw.text((180, 475), "SAMPLE - NOT VALID",
              fill="white", font=get_font(48))

    image.save(os.path.join(OUTPUT, f"synthetic_id_{i + 1:03d}.png"))

print("Synthetic sample generation completed!")
print("Total images generated: 100")
print("Saved in:", OUTPUT)
