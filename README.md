# Deep Learning Solar Irradiance Prediction

A deep learning model for predicting Global Horizontal Irradiance (GHI) from sky camera images and meteorological data using Vision Transformers (ViT) combined with Convolutional Neural Networks.

## Overview

This project implements a multi-modal deep learning approach to solar irradiance forecasting. By combining visual information from dual sky cameras with meteorological measurements and temporal features, the model predicts solar radiation intensity for renewable energy applications.

## Key Features

- **Dual Sky Camera Processing**: Analyzes images from two complementary sky cameras (M and BC views)
- **Vision Transformer Architecture**: Uses patch-based attention mechanisms for robust image feature extraction
- **Multi-Modal Fusion**: Combines visual features with meteorological data and temporal encodings
- **Distributed Training**: Supports multi-GPU training with TensorFlow's MirroredStrategy

## Model Architecture

```
                    ┌─────────────────┐
                    │  Camera M Image │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐
                    │   CNN + ViT     │──────┐
                    └─────────────────┘      │
                                             │
                    ┌─────────────────┐      │    ┌─────────────┐
                    │ Camera BC Image │      ├───►│ Concatenate │
                    └────────┬────────┘      │    └──────┬──────┘
                             │               │           │
                    ┌────────▼────────┐      │           │
                    │   CNN + ViT     │──────┘           │
                    └─────────────────┘                  │
                                                         │
┌─────────────────┐    ┌─────────┐                       │
│ Meteo Features  │───►│ Dense   │───────────────────────┤
└─────────────────┘    └─────────┘                       │
                                                         │
┌─────────────────┐    ┌─────────┐                       │
│ Time Features   │───►│ Dense   │───────────────────────┤
└─────────────────┘    └─────────┘                       │
                                                         │
                                            ┌────────────▼────────────┐
                                            │      MLP + Output       │
                                            │    (GHI Prediction)     │
                                            └─────────────────────────┘
```

## Project Structure

```
deep-learning-solar-irradiance-prediction/
├── notebooks/
│   └── solar_irradiance_prediction.ipynb  # Main training notebook
├── src/                                    # Source code modules
├── models/                                 # Saved model weights
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/deep-learning-solar-irradiance-prediction.git
cd deep-learning-solar-irradiance-prediction
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

The model is trained on a dataset containing:

| Data Type | Description | Shape |
|-----------|-------------|-------|
| Sky Images (M) | Camera M sky view | (N, 250, 250, 3) |
| Sky Images (BC) | Camera BC sky view | (N, 250, 250, 3) |
| GHI Labels | Target irradiance values | (N,) |
| Meteorological | Weather measurements | (N, 17) |
| Timestamps | Date and time | (N,) |

### Meteorological Features Used

- Cloud Opacity
- Wind Speed (10m)
- Surface Pressure
- Clear Sky Value
- Diffuse Horizontal Irradiance (DHI)
- Direct Beam Irradiance (Ebh)

## Model Parameters

| Parameter | Value |
|-----------|-------|
| Image Size | 250 x 250 |
| Patch Size | 16 |
| Projection Dimension | 64 |
| Transformer Layers | 6 |
| Attention Heads | 4 |
| MLP Units | [2048, 1024] |
| Learning Rate | 1e-5 |
| Batch Size | 32 |

## Training

```python
# Using Kaggle/GPU environment
from solar_prediction import create_solar_prediction_model, train_model

model = create_solar_prediction_model(...)
history = train_model(model, train_generator, val_generator, epochs=6)
```

## Results

- **Test RMSE**: ~135 W/m^2
- **Training Time**: ~6 epochs with early stopping
- **GPU Memory**: ~16GB (dual GPU setup)

## Usage

```python
# Load trained model
model.load_weights('models/solar_prediction_weights.h5')

# Make predictions
predictions = model.predict([
    camera_m_images,
    camera_bc_images,
    time_features,
    meteo_features
])

# Convert to W/m^2
ghi_predictions = denormalize_ghi(predictions)
```

## References

- [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## Course

**Deep Learning for Optical Imaging** - Group 17

## Author

**Daniel Abraham Elmaleh**

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Course instructors and teaching assistants
- Kaggle for GPU compute resources
- TensorFlow and Keras teams
