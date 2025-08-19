# Copyright 2025 Chaudhry Ahmed Ali Khan
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import os

# Load best model
model = tf.keras.models.load_model("best_model.h5")

# Set image path (change this to your own image)
img_path = "testcase0.jpg"  # use an actual image of a diseased/healthy leaf

# Load and preprocess the image
img = image.load_img(img_path, target_size=(256, 256))  # same size used in training
img_array = image.img_to_array(img) / 255.0  # normalize
img_array = np.expand_dims(img_array, axis=0)  # make batch of 1

# Predict
predictions = model.predict(img_array)[0]

# Get class names from folder names (same order as used in training)
class_names = sorted(os.listdir("dataset/train"))  # Make sure path matches your training dataset

# Print top predictions
top_indices = predictions.argsort()[::-1]
print("\nTop Predictions:")
for i in top_indices:
    print(f"{class_names[i]}: {predictions[i]:.2f}")
