# Chest X-ray Pneumonia Detection

This project uses a pre-trained DenseNet121 model from PyTorch to classify chest X-ray images as either "NORMAL" or "PNEUMONIA". The dataset is downloaded from Kaggle's "Chest X-Ray Images (Pneumonia)" dataset.

## Features
- Downloads and preprocesses the dataset using Kaggle API.
- Uses transfer learning with DenseNet121.
- Trains the model and plots loss/accuracy curves.
- Makes predictions on validation images.

## Prerequisites
- Python 3.10+
- Kaggle account and API token (place `kaggle.json` in `~/.kaggle/`).
- GPU recommended for training (falls back to CPU).

## Installation
1. Clone the repository:
   ```
   git clone https://github.com/yourusername/chest-xray-pneumonia-detection.git
   cd chest-xray-pneumonia-detection
   ```
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Set up Kaggle API:
   - Download your `kaggle.json` from Kaggle > Account > API.
   - Place it in `~/.kaggle/kaggle.json` and run `chmod 600 ~/.kaggle/kaggle.json`.

## Usage
1. Open the Jupyter notebook:
   ```
   jupyter notebook Xray.ipynb
   ```
2. Run the cells step-by-step:
   - Download the data (downloads to `./Xray_data`).
   - Create dataloaders.
   - Load and train the model.
   - Plot results and make predictions.

## Dataset
- Source: [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- Classes: NORMAL, PNEUMONIA
- The notebook downloads and unzips the data automatically.

## Model
- Pre-trained DenseNet121 with ImageNet weights.
- Fine-tuned on the pneumonia dataset.
- Optimizer: Adam (lr=0.001)
- Loss: CrossEntropyLoss
- Trained for 5 epochs (adjust as needed).

## Results
- After training, loss and accuracy curves are plotted.
- Random predictions are shown on validation images.

## Folder Structure
- `functions/`: Custom helper modules.
- `Xray_data/`: Downloaded dataset (not included in repo; generated at runtime).


## Acknowledgments
- PyTorch and Torchvision for the model and utilities.
- Kaggle for the dataset.