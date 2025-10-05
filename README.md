# Parkinson's Disease Detection using Machine Learning

A machine learning project that predicts Parkinson's disease using voice measurements and Support Vector Machine (SVM) classification[attached_file:1].

## Overview

This project implements a binary classification model to detect Parkinson's disease based on biomedical voice measurements[attached_file:1]. The model uses a Support Vector Machine with a linear kernel to achieve high accuracy in distinguishing between healthy individuals and those with Parkinson's disease[attached_file:1].

## Dataset

The dataset contains 195 voice recordings from individuals, with 24 features including[attached_file:1]:

- **name**: Patient identifier
- **MDVP:Fo(Hz)**: Average vocal fundamental frequency
- **MDVP:Fhi(Hz)**: Maximum vocal fundamental frequency  
- **MDVP:Flo(Hz)**: Minimum vocal fundamental frequency
- **MDVP:Jitter(%)**, **MDVP:Jitter(Abs)**: Measures of variation in fundamental frequency
- **MDVP:RAP**, **MDVP:PPQ**, **Jitter:DDP**: Additional jitter measurements
- **MDVP:Shimmer**, **MDVP:Shimmer(dB)**: Measures of variation in amplitude
- **Shimmer:APQ3**, **Shimmer:APQ5**, **MDVP:APQ**: Amplitude perturbation quotients
- **Shimmer:DDA**: Shimmer measurement
- **NHR**, **HNR**: Noise-to-harmonics ratio and harmonics-to-noise ratio
- **RPDE**, **DFA**: Nonlinear dynamical complexity measures
- **spread1**, **spread2**, **D2**, **PPE**: Nonlinear measures of fundamental frequency variation
- **status**: Health status (1 = Parkinson's, 0 = Healthy)

### Dataset Statistics

- **Total samples**: 195
- **Parkinson's patients**: 147 (75.4%)
- **Healthy individuals**: 48 (24.6%)
numpy
pandas
scikit-learn

## Installation

pip install numpy pandas scikit-learn


## Model Architecture

The project uses a **Support Vector Machine (SVM)** classifier with a linear kernel[attached_file:1]. The workflow includes:

1. **Data Loading**: Reading the Parkinson's dataset from CSV
2. **Data Preprocessing**: Separating features and labels, removing the 'name' column
3. **Train-Test Split**: 80-20 split with stratification to maintain class distribution
4. **Model Training**: SVM with linear kernel trained on voice measurements
5. **Evaluation**: Accuracy assessment on both training and test datasets

## Model Performance

- **Training Accuracy**: 87.18%[attached_file:1]
- **Test Accuracy**: 87.18%[attached_file:1]

The consistent accuracy across training and test sets indicates good generalization without overfitting[attached_file:1].

## Code Structure

├── Parkinsons.ipynb # Main Jupyter notebook
├── parkinsons.csv # Dataset file
└── README.md # Project documentation


## Implementation Details

### Data Preprocessing
Separate features and target
X = parkinsons_data.drop(columns=['name','status'], axis=1)
y = parkinsons_data['status']

Train-test split with stratification
X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

Initialize and train SVM
model = svm.SVC(kernel='linear')
model.fit(X_train, Y_train)


### Prediction System
The model includes a prediction system that accepts individual voice measurement inputs and outputs whether the person has Parkinson's disease[attached_file:1].

## Key Features

- Binary classification for Parkinson's detection
- Feature-rich dataset with 22 voice measurements
- Linear SVM for interpretable results
- Stratified train-test split for balanced evaluation
- Prediction system for individual assessments

## Future Improvements

- Implement cross-validation for robust evaluation
- Experiment with other classification algorithms (Random Forest, XGBoost)
- Feature importance analysis to identify key biomarkers
- Hyperparameter tuning for optimal performance
- Deploy as a web application using Streamlit or Flask

## License

This project is available for educational and research purposes.

## Acknowledgments

Dataset source: UCI Machine Learning Repository - Parkinson's Disease Dataset

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or feedback, please open an issue in the repository.


## Requirements

