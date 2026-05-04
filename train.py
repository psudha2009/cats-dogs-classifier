from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import build_model
import matplotlib.pyplot as plt

# Step 1: Preprocess data
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    'data/train',
    target_size=(128,128),
    batch_size=32,
    class_mode='binary'
)

val_data = val_datagen.flow_from_directory(
    'data/val',
    target_size=(128,128),
    batch_size=32,
    class_mode='binary'
)

# Step 2: Build model
model = build_model()

# Step 3: Train model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=10
)

# Step 4: Save model
model.save("cats_dogs_model.h5")

# Step 5: Plot training results
plt.figure(figsize=(12,4))

# Accuracy plot
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss plot
plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.show()
