import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import os

# Step 1: Load the trained model
model = load_model("cats_dogs_model.h5")

# Step 2: Set the path to your test image
# Replace this with the actual path to your image file
img_path = r"C:\Users\p sudha\OneDrive\Desktop\New folder\data\val\cats\00466-200124776.png"

# Check if file exists
if not os.path.exists(img_path):
    raise FileNotFoundError(f"Image not found at {img_path}")

# Step 3: Load and preprocess the image
img = image.load_img(img_path, target_size=(128,128))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Step 4: Make prediction
prediction = model.predict(img_array)

# Step 5: Interpret result
if prediction[0][0] > 0.5:
    print(f"{img_path} → Dog")
else:
    print(f"{img_path} → Cat")
