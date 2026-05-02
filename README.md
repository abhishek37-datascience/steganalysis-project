# 🔍 Steganalysis Project - Image Steganography Detection

## 🎯 Overview

This project is designed to **detect steganographic images** - images that contain hidden data secretly embedded within them. Think of it as a **digital detective** that can spot when someone has hidden messages or files inside regular-looking photos.

**What does this project do?**
- **Detects hidden data** in images using advanced machine learning techniques
- **Analyzes image features** to find subtle signs of steganography
- **Provides a user-friendly web interface** for easy image analysis
- **Achieves 83.4% accuracy** in detecting steganographic images

**Who is this for?**
This project is perfect for beginners who want to learn about **cybersecurity**, **digital forensics**, and **machine learning** applied to real-world security problems.

## 📊 Datasets

### What data are we using?

We use the **Intel Image Classification Dataset** which contains:
- **Size**: 2,000 natural scene images (buildings, sea, street scenes)
- **Format**: JPEG images (converted to PNG for processing)
- **Source**: Kaggle - Intel Image Classification dataset
- **Description**: Natural photographs perfect for hiding data

### How we create our training data:

1. **Clean Images (Cover)**: 2,000 original photos
2. **Stego Images**: 2,000 photos with hidden data embedded using LSB steganography
3. **Total Dataset**: 4,000 images (50% clean, 50% with hidden data)

### What is LSB Steganography?

**LSB (Least Significant Bit)** steganography works like this:
- Imagine each pixel in an image is represented by numbers (0-255)
- The **least significant bit** (rightmost bit) changes the value by only 1
- Human eyes can't see this tiny change
- We can hide secret messages by replacing these insignificant bits

**Example**: 
- Original pixel: `11010110` (214 in decimal)
- With hidden data: `11010111` (215 in decimal)
- Difference: Only 1/255 - invisible to human eyes!

## 🤖 Algorithms & Methods

### The Simple Explanation

Imagine you're trying to **spot fake money**. Our algorithm works like a **counterfeit detector**:

1. **Step 1**: Look for tiny inconsistencies in the paper texture
2. **Step 2**: Check for unusual patterns in the printing
3. **Step 3**: Use special lights to reveal hidden features

### The Technical Details

We use a **Machine Learning Pipeline** with three main components:

#### 1. **Feature Extraction (V3)** - The Detective's Tools
- **Noise Residual Analysis**: Detects unnatural patterns in image noise
- **Texture Analysis (GLCM)**: Examines how pixels relate to neighbors
- **Frequency Analysis (DCT)**: Looks for unusual patterns in image frequencies
- **LSB Statistics**: Specifically hunts for LSB steganography signs

#### 2. **Principal Component Analysis (PCA)** - Data Compression
- Reduces 243 features down to ~99 most important ones
- Removes redundant information
- Makes the model faster and more accurate

#### 3. **Support Vector Machine (SVM)** - The Decision Maker
- Uses **RBF kernel** for complex pattern recognition
- **Balanced class weights** to handle imbalanced data
- **Optimized hyperparameters** for best performance

**Why this algorithm?**
- ✅ **Proven effective** for steganalysis in research papers
- ✅ **Interpretable** - we can understand which features matter most
- ✅ **Robust** - works well with different types of images
- ✅ **Efficient** - processes images quickly

## 🔄 Project Pipeline

Here's how our **digital detective** works:

```mermaid
graph TD
    A[Upload Image] --> B[Preprocessing
    Resize to 256x256
    Convert to Grayscale]
    B --> C[Feature Extraction V3
    243 statistical features]
    C --> D[StandardScaler
    Normalize features]
    D --> E[PCA Dimension Reduction
    Keep 99% variance]
    E --> F[SVM Classification
    Stego or Clean?]
    F --> G[Show Result
    Confidence Score]
    
    style A fill:#ff9999
    style B fill:#ffcc99
    style C fill:#ffff99
    style D fill:#99ff99
    style E fill:#99ccff
    style F fill:#cc99ff
    style G fill:#ffccff
```

### Step-by-Step Breakdown

#### 1. **Image Upload** 📸
- User uploads any JPEG/PNG image
- System validates file format and size

#### 2. **Preprocessing** 🧹
- **Resize** to 256×256 pixels using "pad_noscale" (preserves original pixels)
- **Convert to grayscale** (focuses on luminance patterns)
- **Normalize** pixel values for consistent processing

#### 3. **Feature Extraction** 🔍
- **243 features** extracted from each image:
  - **Residual statistics** (49 features): Noise patterns after median filtering
  - **LSB analysis** (98 features): Statistical anomalies in least significant bits
  - **GLCM texture** (24 features): Co-occurrence matrix statistics
  - **DCT frequency** (72 features): Discrete Cosine Transform coefficients

#### 4. **StandardScaler** ⚖️
- Centers features around zero
- Scales to unit variance
- Ensures all features contribute equally

#### 5. **PCA Dimension Reduction** 📊
- Reduces from 243 to ~99 components
- Keeps 99% of original variance
- Removes noise and redundancy

#### 6. **SVM Classification** 🎯
- **RBF kernel** handles non-linear patterns
- **C=1000, gamma=0.00036** (optimized values)
- **Balanced class weights** handle 50/50 split

#### 7. **Results Display** 📈
- **Binary classification**: Stego or Clean
- **Confidence score**: How certain the model is
- **Processing time**: Usually under 1 second

## 🚀 Installation & Setup

### Prerequisites

Before you start, make sure you have:
- **Python** 3.7 or higher
- **pip** (Python package installer)
- **Git** (for cloning the repository)
- **8GB RAM** (recommended)

### Quick Start

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/steganalysis-project.git
   cd steganalysis-project
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv stego-env
   source stego-env/bin/activate  # On Windows: stego-env\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install streamlit scipy scikit-learn pandas numpy pillow joblib matplotlib seaborn plotly
   ```

4. **Download pre-trained models** (if not included)
   ```bash
   # Models should be in the models/ directory
   # Download from releases if needed
   ```

5. **Run the web application**
   ```bash
   streamlit run src/app.py
   ```

6. **Open your browser** to `http://localhost:8501`

### Alternative: Using Jupyter Notebooks

For development and experimentation:

1. **Install Jupyter**
   ```bash
   pip install jupyter
   ```

2. **Start Jupyter**
   ```bash
   jupyter notebook
   ```

3. **Open notebooks in order**:
   - `notebooks/00_setup.ipynb` - Data preparation
   - `notebooks/01_feature_building.ipynb` - Feature extraction
   - `notebooks/02_train_svm.ipynb` - Model training

## 💻 Usage Examples

### Using the Web Interface

1. **Upload an image** (JPEG or PNG, max 10MB)
2. **Click "Analyze Image"** 
3. **View results**:
   - **Green checkmark**: Clean image (no hidden data detected)
   - **Red warning**: Steganographic image (hidden data detected)
   - **Confidence score**: Model certainty (0-100%)

### Using the Python API

```python
from src.features import extract_features_v3
from src.preprocess import preprocess_path
import joblib

# Load pre-trained model
model = joblib.load("models/pipeline_tuned.pkl")

# Process image
image_path = "suspicious_photo.jpg"
features = extract_features_v3(image_path)

# Make prediction
prediction = model.predict([features])[0]
probability = model.predict_proba([features])[0]

if prediction == 1:
    print(f"🚨 Steganographic image detected! Confidence: {probability[1]:.1%}")
else:
    print(f"✅ Clean image. Confidence: {probability[0]:.1%}")
```

### Batch Processing Multiple Images

```python
import os
from pathlib import Path
import pandas as pd

# Process entire folder
folder_path = Path("test_images")
results = []

for image_file in folder_path.glob("*.jpg"):
    features = extract_features_v3(image_file)
    prediction = model.predict([features])[0]
    probability = model.predict_proba([features])[0]
    
    results.append({
        'filename': image_file.name,
        'prediction': 'Stego' if prediction == 1 else 'Clean',
        'confidence': max(probability)
    })

# Save results
results_df = pd.DataFrame(results)
results_df.to_csv("batch_analysis_results.csv", index=False)
```

## 📈 Performance

### Model Performance (Tuned Model)

| Metric | Score | What it means |
|--------|--------|---------------|
| **Accuracy** | 83.4% | Overall correctness |
| **Precision** | 80.5% | When predicting "Stego", correct 80.5% of the time |
| **Recall** | 88.0% | Finds 88% of all actual stego images |
| **F1-Score** | 84.1% | Balanced precision and recall |

### Confusion Matrix

|              | Predicted Clean | Predicted Stego |
|--------------|-----------------|-----------------|
| **Actual Clean** | 315 (39.4%) | 85 (10.6%) |
| **Actual Stego** | 48 (6.0%) | 352 (44.0%) |

### System Requirements

- **Minimum**: 4GB RAM, 2 CPU cores
- **Recommended**: 8GB RAM, 4 CPU cores  
- **Optimal**: 16GB RAM, 8+ CPU cores
- **Storage**: 2GB for models and sample data

## 📁 Project Structure

```
steganalysis_project/
├── README.md                     # This file - project documentation
├── requirements.txt              # Python dependencies
├── src/                          # Source code
│   ├── __init__.py
│   ├── app.py                    # Streamlit web application
│   ├── features.py               # Feature extraction algorithms
│   ├── preprocess.py             # Image preprocessing
│   └── utils.py                  # Utility functions
├── models/                       # Pre-trained models
│   ├── pipeline_tuned.pkl        # Complete tuned pipeline
│   ├── scaler_tuned.pkl          # Feature scaler
│   ├── pca_tuned.pkl             # Dimension reduction
│   ├── svm_tuned.pkl             # SVM classifier
│   └── train_config_tuned.json   # Model configuration
├── data/                         # Dataset and features
│   ├── features_v3.csv           # Extracted features (4,000 images)
│   ├── labels.csv                # Image labels (0=clean, 1=stego)
│   ├── cover/                    # Clean images
│   ├── stego/                    # Steganographic images
│   └── _raw/                     # Original downloaded data
├── notebooks/                    # Jupyter notebooks
│   ├── 00_setup.ipynb           # Data preparation
│   ├── 01_feature_building.ipynb # Feature extraction
│   └── 02_train_svm.ipynb       # Model training
├── reports/                      # Evaluation results
│   └── metrics.json             # Model performance metrics
└── docs/                         # Additional documentation
    ├── algorithm_explanation.md
    └── feature_reference.md
```

## 📋 Requirements

### Core Dependencies

```txt
streamlit>=1.28.0      # Web interface
scipy>=1.10.0          # Scientific computing
scikit-learn>=1.3.0    # Machine learning
pandas>=1.5.0          # Data manipulation
numpy>=1.24.0          # Numerical computing
Pillow>=9.5.0          # Image processing
joblib>=1.3.0          # Model serialization
matplotlib>=3.7.0      # Plotting
seaborn>=0.12.0        # Statistical visualization
plotly>=5.15.0         # Interactive charts
```

### Development Dependencies

```txt
jupyter>=1.0.0          # Interactive notebooks
pytest>=7.4.0          # Testing framework
black>=23.0.0          # Code formatting
flake8>=6.0.0          # Code linting
```

## 🧪 Testing

Run the test suite to verify everything works:

```bash
# Run all tests
python -m pytest tests/

# Test specific components
python -m pytest tests/test_features.py
python -m pytest tests/test_preprocessing.py

# Run with coverage
python -m pytest --cov=src tests/
```

## 🤝 Contributing

We welcome contributions! Here's how you can help:

### For Beginners

1. **Find an issue** labeled "good first issue"
2. **Fork** the repository
3. **Create** a new branch (`git checkout -b feature-name`)
4. **Make** your changes
5. **Test** your changes
6. **Commit** with clear messages
7. **Push** to your branch
8. **Open** a Pull Request

### What We're Looking For

- 🐛 **Bug reports**: Found an issue? Let us know!
- 📚 **Documentation**: Help improve our guides
- ✨ **Features**: Suggest new functionality
- 🎨 **UI/UX**: Improve the web interface
- 🧪 **Tests**: Add more test coverage

### Code Style Guidelines

- Use **descriptive variable names** (`image_features` not `feats`)
- Add **docstrings** to all functions
- **Comment complex logic** for beginners
- Follow **PEP 8** style guidelines
- Write **unit tests** for new features

## 📚 Learning Resources

### Steganography Basics
- [What is Steganography?](https://www.techtarget.com/searchsecurity/definition/steganography)
- [LSB Steganography Tutorial](https://www.geeksforgeeks.org/lsb-based-image-steganography-using-python/)
- [Digital Forensics Overview](https://www.nist.gov/itl/ssd/digital-forensics)

### Machine Learning for Security
- [Introduction to ML Security](https://www.coursera.org/learn/machine-learning-security)
- [Feature Engineering Guide](https://www.analyticsvidhya.com/blog/2016/07/practical-guide-data-preprocessing-in-python/)
- [SVM Classification Tutorial](https://www.analyticsvidhya.com/blog/2021/09/support-vector-machinessvm-a-complete-guide-for-beginners/)

### Image Processing
- [Digital Image Fundamentals](https://www.tutorialspoint.com/dip/index.htm)
- [GLCM Texture Analysis](https://www.researchgate.net/publication/243135534_Gray_Level_Co-occurrence_Matrices_GLCM_Feature_Extraction)
- [DCT Transform](https://www.tutorialspoint.com/dip/discrete_cosine_transform.htm)

## 🗺️ Roadmap

### Current Features (v1.0)
- ✅ Web interface for image analysis
- ✅ Advanced feature extraction (V3)
- ✅ Optimized SVM pipeline
- ✅ Real-time predictions
- ✅ Batch processing capability

### Upcoming Features (v1.1)
- 🔄 **Multiple steganography types** (LSB, DCT, Wavelet)
- 🔄 **Deep learning models** (CNN, ResNet)
- 🔄 **Video steganalysis** support
- 🔄 **Mobile app** interface
- 🔄 **API endpoints** for integration

### Future Vision (v2.0)
- 📱 **Real-time detection** in web browsers
- ⚡ **GPU acceleration** for faster processing
- 🔗 **Cloud deployment** with auto-scaling
- 🌍 **Multi-language** support
- 🤖 **AI-powered** feature engineering

## 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

### What this means:
- ✅ **Use commercially** - in your business or products
- ✅ **Modify freely** - adapt to your needs
- ✅ **Distribute** - share with others
- ❗ **Include license** - keep the original license
- ❗ **Give credit** - mention the original authors

## 🙏 Acknowledgments

- **Intel Corporation** for providing the image dataset
- **Research Community** for steganalysis algorithms and techniques
- **Open Source Contributors** who made the libraries we use
- **Academic Papers** that inspired our feature extraction approach
- **Streamlit Team** for the amazing web framework

## 📞 Contact & Support

- **Project Maintainer**: [Your Name]
- **Email**: [your.email@example.com]
- **GitHub Issues**: [Report bugs or request features](https://github.com/your-username/steganalysis-project/issues)
- **Discussions**: [Ask questions or share ideas](https://github.com/your-username/steganalysis-project/discussions)
- **Security Issues**: Please email directly for security-related concerns

---

## ⭐ Star History

If this project helps you learn about steganalysis and machine learning, please give it a star! ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=your-username/steganalysis-project&type=Date)](https://star-history.com/#your-username/steganalysis-project&Date)

---

**Happy Learning!** 🎉

*Remember: This project demonstrates how machine learning can solve real cybersecurity challenges. Whether you're a student, researcher, or security professional, we hope this helps you understand the fascinating world of digital forensics and steganalysis!*

**🔒 Ethical Note**: This tool is designed for legitimate security research, digital forensics, and educational purposes. Please use it responsibly and in accordance with all applicable laws and regulations.*