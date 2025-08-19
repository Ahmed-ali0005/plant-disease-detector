# Plant Leaf Disease Detection

This project uses  custom  **Convolutional Neural Network (CNN)** built with TensorFlow/Keras to classify plant leaves into **healthy** or **diseased** categories.  
It can detect the following conditions from leaf images:

- **Downy Mildew**  
- **Early Blight**  
- **Fusarium Wilt**  
- **Healthy**  
- **Powdery Mildew**  
- **Rust**

---

## Project Structure

plant-leaf-disease-detector/
│
├── dataset/                # Training and validation dataset
│ ├── train/
│ │ ├── dowrey_mildew/
│ │ ├── early_blight/
│ │ ├── fusarium_wilt/
│ │ ├── healthy/
│ │ ├── powdery_mildew/
│ │ └── rust/
│ └── val/
│ ├── dowrey_mildew/
│ ├── early_blight/
│ ├── fusarium_wilt/
│ ├── healthy/
│ ├── powdery_mildew/
│ └── rust/
│
├── train_model.py          # Script to train CNN model
├── predict_image.py        # Script to test model on single leaf image
├── best_model.h5           # Best trained model (saved automatically)
├── final_model.h5          # Final trained model
└── testcase0.jpg           # Example test image

## Requirements

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib

### Install dependencies

```bash
pip install tensorflow numpy matplotlib
```

## Usage

### Run Training:

```bash
python train_model.py 
```
This will:
  -  Train the CNN on the provided dataset
  -  Use data augmentation (rotation, zoom, flips)
  -  Apply early stopping to prevent overfitting
  -  Save the best model as best_model.h5

### Making Predictions:

```bash
python predict_image.py
```
By default, this will run inference on testcase0.jpg
You can change the image path inside predict_image.py

## Example Output

    Top Predictions:
    rust: 0.85
    powdery_mildew: 0.10
    healthy: 0.05

## Model Architecture

- Conv2D + MaxPooling layers (32 → 64 → 128 filters)
- Flatten → Dense (128 ReLU) → Dropout (0.5)
- Output Softmax Layer (6 classes)

Loss function: categorical_crossentropy
Optimizer: Adam
Metrics: accuracy

# License

This project is licensed under the Apache License 2.0.

You are free to: Use the code for personal, academic, or commercial purposes Modify, adapt, or improve the code Distribute the original or modified code

Conditions: You must include a copy of the Apache 2.0 license with any redistribution Retain copyright and attribution notices Clearly indicate if you modified any files The software is provided “as-is,” without any warranty

For the full license, see the LICENSE file.