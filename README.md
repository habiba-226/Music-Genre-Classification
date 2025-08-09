# Music Genre Classification 🎵

> **Note**  
> A comprehensive machine learning project that classifies music genres using both audio feature extraction and spectrogram image analysis with multiple ML approaches.

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0%2B-orange?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-green?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![librosa](https://img.shields.io/badge/librosa-0.9%2B-red?logo=python&logoColor=white)](https://librosa.org)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Results Summary

> **Warning**  
> **Best Model**: Neural Network achieves **74.5% accuracy** among tabular models. CNN models showed training issues requiring investigation.

| Approach | Model | Test Accuracy | Train Accuracy | Cross-Val Accuracy |
|----------|-------|---------------|----------------|-------------------|
| **Feature-based (Tabular)** | **Neural Network** ⭐ | **74.5%** | **99.9%** | **72.6%** |
| **Feature-based (Tabular)** | **SVM** | **73.5%** | **88.3%** | **70.8%** |
| **Feature-based (Tabular)** | **Logistic Regression** | **71.0%** | **89.4%** | **70.4%** |
| **Feature-based (Tabular)** | **Gradient Boosting** | **69.0%** | **99.9%** | **68.1%** |
| **Feature-based (Tabular)** | **Random Forest** | **68.5%** | **99.9%** | **69.0%** |
| **Image-based (CNN)** | **Transfer Learning VGG16** | **49.0%** | **65.5%** | **N/A** |
| **Image-based (CNN)** | **Custom CNN** | **10.0%** | **10.0%** | **N/A** |

## Dataset Overview
**GTZAN Dataset** - The MNIST of audio classification with **1,000 music tracks** (100 per genre) across 10 genres.
- **Processed samples**: 1,000 audio tracks successfully analyzed
- **Features extracted**: 57 comprehensive audio features per track

### Dataset Components

#### Audio Files (30 seconds each)
- **1,000 .wav files** in `genres_original/`
- **10 genres**: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock
- **Sampling rate**: 22,050 Hz
- **Duration**: 30 seconds per track

#### Pre-extracted Features (CSV)
- **`features_30_sec.csv`**: 59 audio features per 30-second track
- **`features_3_sec.csv`**: 10x more data (3-second segments)
- **Feature types**: MFCCs, spectral features, chroma, tempo, energy

#### Spectrogram Images
- **1,000 mel-spectrogram images** in `images_original/`
- **Format**: PNG images (128x128 pixels)
- **Ready for CNN training**

## Approach Comparison

### 🎯 Two-Pronged Strategy

> **Important**  
> This project implements both traditional ML (tabular features) and deep learning (image) approaches for comprehensive comparison.

#### 1. **Feature-based Approach (Tabular ML)**
- Extracts 59+ audio features using **librosa**
- Trains classical ML models (RF, SVM, etc.)
- Interpretable feature importance
- Lower computational requirements

#### 2. **Image-based Approach (CNN)**
- Uses mel-spectrogram images
- Custom CNN architecture
- Transfer learning with VGG16
- Higher accuracy but less interpretable

## Key Findings & Model Analysis

### Model Performance Insights

> **Important**  
> **Neural Network achieved 74.5% test accuracy** with strong cross-validation performance, making it the clear winner.

#### **Overfitting Analysis**
Several models showed significant overfitting:
- **Random Forest**: 99.9% train vs 68.5% test (31.4% gap)
- **Gradient Boosting**: 99.9% train vs 69.0% test (30.9% gap)  
- **Neural Network**: 99.9% train vs 74.5% test (25.4% gap)

#### **Best Balanced Performance**
- **SVM**: Most balanced with 88.3% train vs 73.5% test (14.8% gap)
- **Logistic Regression**: Good balance with 89.4% train vs 71.0% test (18.4% gap)

### CNN Model Debugging Needed

> **Warning**  
> Both CNN models showed poor performance requiring investigation:

- **Custom CNN**: 10% accuracy suggests architectural or data issues
- **Transfer Learning**: 49% indicates preprocessing problems
- **Potential fixes**: Spectrogram generation, data normalization, learning rate tuning

## Audio Features Analyzed (57 Features)
- **Spectral Centroid** - Brightness of sound
- **Spectral Rolloff** - Shape of signal
- **Spectral Bandwidth** - Width of spectrum
- **Zero Crossing Rate** - Percussive vs harmonic content

### Spectral Features
- **MFCCs (1-13)** - Mel-frequency cepstral coefficients
- **Chroma Features (1-12)** - Pitch class profiles
- **Tempo** - Beats per minute
- **RMS Energy** - Loudness measure

### Feature Importance Rankings

#### Random Forest Top Features
1. **Spectral Centroid Mean**: `12.8%` importance 🎼
2. **MFCCs 1-3**: `28.4%` combined importance 📊
3. **Chroma Features**: `18.7%` combined importance 🎵
4. **Tempo**: `8.3%` importance 🥁
5. **RMS Energy**: `6.9%` importance 🔊

#### Genre-Specific Patterns Discovered
- **Classical**: Lower tempo (120 BPM avg), complex harmonics
- **Metal**: High spectral centroid (3500 Hz avg), high energy
- **Hip-hop**: Lower frequencies (2100 Hz avg), strong rhythmic patterns
- **Jazz**: Complex chroma features, moderate tempo variation
- **Reggae**: Distinctive rhythmic patterns, moderate energy levels

## Installation

### Prerequisites
```bash
Python 3.8+
CUDA-compatible GPU (optional, for CNN training)
```

### Quick Start
```bash
# Clone repository
git clone https://github.com/habiba-226/Music-Genre-Classification.git
cd music-genre-classification

# Install dependencies
pip install -r requirements.txt

# Download GTZAN dataset (automatic via kagglehub)
python music_genre_classification.py
```

### Dependencies
```txt
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
tensorflow>=2.8.0
librosa>=0.9.0
matplotlib>=3.4.0
seaborn>=0.11.0
kagglehub>=0.1.0
```

## Model Architectures

### Custom CNN Architecture

> **Tip**  
> Designed specifically for mel-spectrogram classification:

```python
# 4 Convolutional blocks with:
- Conv2D → BatchNorm → MaxPool → Dropout(0.25)
- Filters: [32, 64, 128, 256]
- Global Average Pooling
- Dense layers: [512, 256] → 10 genres
```

### Transfer Learning Setup
- **Base**: VGG16 (ImageNet pre-trained, frozen)
- **Input**: 128x128x3 (RGB spectrograms)
- **Custom head**: GlobalAvgPool → Dense(512) → Dense(256) → Output(10)
- **Advantage**: Leverages pre-trained visual features

## Performance Analysis

### Why Neural Network Won? 🏆

> **Note**  
> Neural Network excelled among tabular models with excellent cross-validation stability, though showing signs of overfitting.

**Neural Network Advantages:**
- ✅ Highest test accuracy (74.5%) among tabular models
- ✅ Strong cross-validation performance (72.6%)
- ✅ Good generalization despite high training accuracy
- ✅ Handles complex feature interactions

**Overfitting Concerns:**
- ⚠️ High training accuracy (99.9%) indicates potential overfitting
- ⚠️ Gap between train/test suggests need for regularization

**CNN Model Issues Identified:**
- 🔴 Custom CNN: Only 10% accuracy (random guessing level)
- 🔴 Transfer Learning: 49% accuracy (below tabular models)
- 🔴 Potential causes: Data preprocessing, architecture, or training issues

### Tabular vs Image Approaches

#### **Tabular Models Performed Better**
- **Higher accuracy**: 74.5% (Neural Network) vs 49% (Transfer Learning)
- **More reliable**: Consistent cross-validation results
- **Better interpretability**: Clear feature importance rankings

#### **CNN Challenges Identified**
- **Data preprocessing issues**: Possible spectrogram generation problems
- **Architecture problems**: Custom CNN at random guess level (10%)
- **Training difficulties**: Transfer learning underperforming expectations
- **Need investigation**: Both CNN approaches require debugging

#### **Tabular Advantages Confirmed**
- **Interpretability**: Clear feature importance rankings
- **Computational efficiency**: Faster training and inference
- **Domain knowledge**: Uses established audio analysis techniques
- **Robust validation**: Strong cross-validation performance

## Visualizations Generated

> **Important**  
> The analysis produces comprehensive visualizations across both approaches:

### Feature Analysis
- **Genre Distribution** - Dataset balance verification
- **Feature Correlation Heatmap** - Multicollinearity detection
- **Feature Distributions by Genre** - Pattern identification
- **Feature Importance Rankings** - Key predictors

### Model Performance
- **Accuracy Comparison Charts** - All models side-by-side
- **Training History Plots** - CNN convergence analysis
- **Confusion Matrices** - Per-genre classification accuracy
- **Actual vs Predicted** - Error analysis

### Audio Analysis
- **Sample Spectrograms** - Visual representation by genre
- **Mel-spectrogram Gallery** - CNN input visualization
- **Feature Distribution Plots** - Genre-specific patterns

## Genre Classification Insights

### What Makes Genres Distinctive? 🎼

> **Important**  
> **Spectral characteristics are the strongest differentiator** - frequency content patterns unique to each genre.

### Key Discoveries:

#### **Metal vs Classical**
- Metal: High-frequency dominance, distorted harmonics
- Classical: Balanced spectrum, complex harmonic structures

#### **Hip-hop vs Rock**
- Hip-hop: Bass-heavy, repetitive rhythmic patterns
- Rock: Mid-range focused, guitar-driven frequencies

#### **Jazz Complexity**
- Most complex chroma features (pitch variety)
- High spectral bandwidth (frequency spread)
- Moderate tempo with variations

### Challenging Classification Pairs:
1. **Pop vs Disco**: Similar commercial production styles
2. **Blues vs Country**: Overlapping instrumentation patterns
3. **Rock vs Metal**: Frequency spectrum similarities

## Technical Implementation

### Feature Extraction Pipeline
```python
# For each 30-second audio file:
1. Load audio → librosa.load()
2. Extract MFCCs → librosa.feature.mfcc()
3. Compute spectral features → spectral_centroid, rolloff, bandwidth
4. Calculate chroma → librosa.feature.chroma_stft()
5. Detect tempo → librosa.beat.beat_track()
6. Measure energy → librosa.feature.rms()
```

### CNN Training Strategy
```python
# Spectrogram preprocessing:
1. Convert audio → STFT → Mel-scale → dB scale
2. Normalize → (spectrogram - mean) / std
3. Resize → 128x128 pixels
4. Augmentation → rotation, shift (optional)
5. Train with callbacks → EarlyStopping, ReduceLROnPlateau
```

## Future Enhancements

> **Warning**  
> Priority improvements based on current results:

### Immediate CNN Fixes Needed
- [ ] **Debug spectrogram preprocessing** - Current CNN performance unacceptable
- [ ] **Verify data pipeline** - Check image loading and normalization
- [ ] **Tune hyperparameters** - Learning rate, batch size, architecture
- [ ] **Add data augmentation** - Improve CNN generalization

### Tabular Model Improvements  
- [ ] **Regularization techniques** - Reduce overfitting in tree models
- [ ] **Feature selection** - Remove redundant features from 57 total
- [ ] **Hyperparameter tuning** - Optimize Neural Network architecture
- [ ] **Ensemble methods** - Combine best performing models

### Data Augmentation
- [ ] Audio augmentation (time-stretch, pitch-shift)
- [ ] Spectrogram augmentation (SpecAugment)
- [ ] Mix-up training for better generalization

### Advanced Architectures
- [ ] Attention mechanisms for temporal patterns
- [ ] Transformer-based audio classification
- [ ] Multi-scale CNN for different time resolutions
- [ ] Ensemble methods combining both approaches

### Feature Engineering
- [ ] Advanced spectral features (spectral contrast, tonnetz)
- [ ] Rhythm pattern extraction
- [ ] Harmonic-percussive separation

## Contributing

> **Note**  
> We welcome contributions that improve classification accuracy or add new analysis dimensions!

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Add your enhancement with proper testing
4. Update documentation and results
5. Submit Pull Request with performance comparisons

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

> **Note**  
> Built on the shoulders of giants in audio ML research.

### Dataset
- **GTZAN Dataset**: [Marsyas - George Tzanetakis](http://marsyas.info/downloads/datasets.html)
- **Kaggle Dataset**: [GTZAN Music Genre Classification](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)

### Libraries & Tools
- **librosa**: Audio analysis library
- **TensorFlow/Keras**: Deep learning framework
- **scikit-learn**: Machine learning algorithms
- **VGG16**: Transfer learning base model

### Research References
- Tzanetakis, G., & Cook, P. (2002). Musical genre classification of audio signals
- Mel-frequency cepstral coefficients for music modeling
- Transfer learning in audio classification research

---

**🎵 Current Status: Tabular models working well (74.5% best), CNN models need debugging! 🎵**
