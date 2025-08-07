import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixel values to [0, 1]
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

def create_3digit_dataset(x_data, y_data, num_samples=50000):
    """
    Create 3-digit images by concatenating 3 MNIST digits horizontally
    """
    # Create arrays to store 3-digit images and labels
    digit_images = []
    digit_labels = []
    
    for i in range(num_samples):
        # Randomly select 3 indices
        idx1, idx2, idx3 = np.random.choice(len(x_data), 3, replace=True)
        
        # Get the three digits and their labels
        img1, img2, img3 = x_data[idx1], x_data[idx2], x_data[idx3]
        label1, label2, label3 = y_data[idx1], y_data[idx2], y_data[idx3]
        
        # Concatenate images horizontally
        combined_img = np.concatenate([img1, img2, img3], axis=1)  # Shape: (28, 84)
        
        # Create 3-digit label (e.g., if digits are 1, 2, 3 -> label is 123)
        combined_label = label1 * 100 + label2 * 10 + label3
        
        digit_images.append(combined_img)
        digit_labels.append(combined_label)
    
    return np.array(digit_images), np.array(digit_labels)

# Generate 3-digit training and test datasets
print("Generating 3-digit training dataset...")
x_train_3digit, y_train_3digit = create_3digit_dataset(x_train, y_train, 60000)

print("Generating 3-digit test dataset...")
x_test_3digit, y_test_3digit = create_3digit_dataset(x_test, y_test, 10000)

# Reshape for CNN (add channel dimension)
x_train_3digit = x_train_3digit.reshape(-1, 28, 84, 1)
x_test_3digit = x_test_3digit.reshape(-1, 28, 84, 1)

print(f"Training data shape: {x_train_3digit.shape}")
print(f"Training labels shape: {y_train_3digit.shape}")
print(f"Test data shape: {x_test_3digit.shape}")
print(f"Label range: {y_train_3digit.min()} to {y_train_3digit.max()}")

def create_cnn_model():
    """
    Create CNN model for 3-digit prediction
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(28, 84, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block - removed extra pooling
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.Dropout(0.25),
        
        # Global Average Pooling instead of another MaxPooling
        layers.GlobalAveragePooling2D(),
        
        # Dense layers
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        
        # Output layer - 1000 classes (000 to 999)
        layers.Dense(1000, activation='softmax')
    ])
    
    return model

# Create and compile model
model = create_cnn_model()
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Display model architecture
model.summary()

# Define callbacks
callbacks = [
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-7),
    keras.callbacks.ModelCheckpoint('best_3digit_model.h5', save_best_only=True)
]

# Train the model
print("Training the model...")
history = model.fit(
    x_train_3digit, y_train_3digit,
    batch_size=128,
    epochs=20,
    validation_split=0.15,
    callbacks=callbacks,
    verbose=1
)

# Evaluate the model
print("\nEvaluating on test set...")
test_loss, test_accuracy = model.evaluate(x_test_3digit, y_test_3digit, verbose=0)
print(f"Test Accuracy: {test_accuracy:.4f}")

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()

# Function to predict and visualize results
def predict_3digit_number(model, x_data, y_data, num_samples=5):
    """
    Make predictions and visualize results
    """
    # Get random samples
    indices = np.random.choice(len(x_data), num_samples, replace=False)
    
    # Make predictions
    predictions = model.predict(x_data[indices])
    predicted_labels = np.argmax(predictions, axis=1)
    
    plt.figure(figsize=(15, 3))
    
    for i, idx in enumerate(indices):
        plt.subplot(1, num_samples, i + 1)
        plt.imshow(x_data[idx].reshape(28, 84), cmap='gray')
        plt.title(f'True: {y_data[idx]:03d}\nPred: {predicted_labels[i]:03d}')
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()
    
    return predicted_labels

# Make predictions on test samples
print("\nMaking predictions on test samples...")
predictions = predict_3digit_number(model, x_test_3digit, y_test_3digit, 8)

# Calculate digit-wise accuracy
def calculate_digit_accuracy(y_true, y_pred):
    """
    Calculate accuracy for each digit position
    """
    # Extract individual digits
    true_d1 = y_true // 100
    true_d2 = (y_true % 100) // 10
    true_d3 = y_true % 10
    
    pred_d1 = y_pred // 100
    pred_d2 = (y_pred % 100) // 10
    pred_d3 = y_pred % 10
    
    acc_d1 = np.mean(true_d1 == pred_d1)
    acc_d2 = np.mean(true_d2 == pred_d2)
    acc_d3 = np.mean(true_d3 == pred_d3)
    
    return acc_d1, acc_d2, acc_d3

# Calculate detailed accuracy metrics
test_predictions = model.predict(x_test_3digit)
test_pred_labels = np.argmax(test_predictions, axis=1)

acc_digit1, acc_digit2, acc_digit3 = calculate_digit_accuracy(y_test_3digit, test_pred_labels)

print(f"\nDetailed Accuracy Results:")
print(f"Overall 3-digit accuracy: {test_accuracy:.4f}")
print(f"First digit accuracy: {acc_digit1:.4f}")
print(f"Second digit accuracy: {acc_digit2:.4f}")
print(f"Third digit accuracy: {acc_digit3:.4f}")

# Save the model
model.save('mnist_3digit_cnn_model.h5')
print("\nModel saved as 'mnist_3digit_cnn_model.h5'")

# Function to make prediction on new 3-digit image
def predict_new_image(model, image_path=None, custom_image=None):
    """
    Predict 3-digit number from a new image
    """
    if custom_image is not None:
        img = custom_image
    else:
        # Load and preprocess image if path provided
        img = keras.preprocessing.image.load_img(image_path, 
                                               color_mode='grayscale',
                                               target_size=(28, 84))
        img = keras.preprocessing.image.img_to_array(img)
    
    # Normalize and reshape
    img = img.astype('float32') / 255.0
    img = img.reshape(1, 28, 84, 1)
    
    # Make prediction
    prediction = model.predict(img)
    predicted_label = np.argmax(prediction)
    confidence = np.max(prediction)
    
    return predicted_label, confidence

print("\nModel training completed!")
print("You can use predict_new_image() function to make predictions on new images.")