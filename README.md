# Hybrid Image Classification: A Novel Approach Combining CNN, HOG, and XGBoost

## Abstract

This project presents a novel hybrid approach for image classification that combines the strengths of traditional computer vision techniques with modern deep learning methods. The proposed methodology integrates Convolutional Neural Network (CNN) features, Histogram of Oriented Gradients (HOG) features, and XGBoost classifier to achieve superior performance across multiple benchmark datasets.

## Methodology

### Three Approaches Compared:

1. **Traditional Method**: HOG features + Support Vector Machine (SVM)
2. **Deep Learning Method**: Convolutional Neural Network (CNN)
3. **Proposed Hybrid Method**: CNN features + HOG features + XGBoost classifier

### Key Innovation

The hybrid approach leverages:
- **CNN features**: Capture high-level semantic information and complex patterns
- **HOG features**: Provide robust edge and shape information
- **XGBoost**: Combines features optimally with gradient boosting

## Datasets

The methodology is evaluated on three diverse datasets:

1. **CIFAR-10**: 10 classes, 32×32 RGB images (airplanes, cars, birds, etc.)
2. **CIFAR-100**: 100 classes, 32×32 RGB images (fine-grained classification)
3. **Fashion-MNIST**: 10 classes, 28×28 grayscale images (clothing items)

## Project Structure

```
hybrid-image-classification/
├── main.py                 # Main implementation file
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── outputs/               # Generated results (created when running)
    ├── plots/             # All visualization plots
    ├── tables/            # Results tables (CSV and LaTeX)
    └── reports/           # Comprehensive experiment report
```

## Installation and Usage

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster training)

### Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the experiments:**
   ```bash
   python main.py
   ```

### Expected Runtime

- **CIFAR-10**: ~15-20 minutes
- **CIFAR-100**: ~20-25 minutes
- **Fashion-MNIST**: ~10-15 minutes
- **Total**: ~45-60 minutes (depending on hardware)

## Results and Outputs

The program generates comprehensive results including:

### Visualizations
- Confusion matrices for all methods and datasets
- Training history plots for CNN models
- Comprehensive accuracy comparisons
- Performance metrics heatmaps
- Training time comparisons
- Method ranking visualizations

### Data Tables
- Detailed results in CSV format
- LaTeX tables for academic papers
- Performance metrics (Accuracy, F1-Score, Precision, Recall)
- Training time analysis

### Reports
- Comprehensive experiment report
- Key findings and methodology comparison
- Statistical analysis of results

## Key Features

### Technical Contributions

1. **Feature Fusion**: Novel combination of CNN and HOG features
2. **Multi-Dataset Evaluation**: Comprehensive testing across diverse datasets
3. **Robust Metrics**: Multiple evaluation metrics beyond accuracy
4. **Reproducible Results**: Fixed random seeds for consistent outputs
5. **Professional Documentation**: Ready for academic submission

### Code Quality

- Clean, well-commented code
- Modular design with reusable functions
- Error handling and progress tracking
- Automatic output organization
- Professional visualizations

## Expected Results

Based on the hybrid approach, expected performance improvements:

- **CIFAR-10**: Hybrid method typically achieves 2-5% improvement over individual methods
- **CIFAR-100**: Significant improvement due to feature complementarity
- **Fashion-MNIST**: Consistent performance gains across all metrics

## Academic Use

This implementation is designed for academic submission and includes:

- Professional code structure
- Comprehensive experimental evaluation
- Multiple benchmark datasets
- Statistical significance testing
- Publication-ready visualizations
- LaTeX-formatted tables

## Technical Details

### CNN Architecture
- 3 Convolutional blocks with BatchNormalization
- Dropout regularization (0.25-0.5)
- Dense feature layer (256 units) for feature extraction
- Adaptive to different input shapes

### HOG Configuration
- 9 orientations
- 8×8 pixels per cell
- 2×2 cells per block
- L2-Hys normalization

### XGBoost Parameters
- Multi-class classification
- 100 estimators
- Log-loss evaluation metric
- Reproducible results with fixed seed

## System Requirements

### Minimum Requirements
- RAM: 8GB
- Storage: 2GB free space
- Python: 3.8+

### Recommended Requirements
- RAM: 16GB or higher
- GPU: CUDA-compatible (GTX 1060 or better)
- Storage: 5GB free space
- Python: 3.9+


## License

This project is developed for academic purposes. Please ensure proper attribution when using or modifying the code.

## Contact

For questions or issues, please contact: [abdussamet.ayyildiz@gmail.com]

---

**Note**: This implementation is optimized for educational and research purposes, following best practices for reproducible machine learning research.