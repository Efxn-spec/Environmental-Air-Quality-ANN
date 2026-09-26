# Machine Learning for Environmental Monitoring using Artificial Neural Networks (ANN)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Latest-F7931E.svg)](https://scikit-learn.org/)
[![Course](https://img.shields.io/badge/UTM-SAIA2113%20Machine%20Learning-red.svg)]()

> Application of Deep Artificial Neural Networks (ANN) for real-time air quality classification and forecasting using multi-sensor environmental data, featuring ethical AI considerations and hyperparameter tuning.

---

## 📌 Project Overview

Air pollution presents significant environmental and public health hazards. Traditional stationary air monitoring stations are expensive, sparsely deployed, and limited in spatial granularity.

This project investigates the deployment of **Artificial Neural Networks (ANN)** to classify air quality sensor readings into operational health categories (`Good` vs. `Poor`). Using multi-sensor chemical responses from the **UCI Air Quality Dataset**, the ANN models complex non-linear interactions between gaseous pollutants (CO, NMHC, NOx, NO2) and atmospheric conditions (temperature, relative humidity).

---

## 🔬 System Architecture & Methodology

### 1. Dataset & Preprocessing
- **Source**: UCI Machine Learning Repository (Air Quality Data Set - 9,358 hourly averaged responses from chemical sensor arrays).
- **Data Preprocessing**:
  - Missing value imputation: Replacing sensor fault flags (`-200`) using feature-wise median imputation.
  - Normalization: `StandardScaler` standardizing features to zero mean and unit variance.
  - Stratified Split: 70% Train, 15% Validation, 15% Test.

### 2. Neural Network Topology
- **Input Layer**: Multi-dimensional environmental sensor inputs.
- **Hidden Layer 1**: 64 neurons, ReLU activation, Batch Normalization, Dropout (0.3).
- **Hidden Layer 2**: 32 neurons, ReLU activation, Dropout (0.2).
- **Hidden Layer 3**: 16 neurons, ReLU activation.
- **Output Layer**: 1 neuron with Sigmoid activation for binary classification (`Good` vs `Poor`).
- **Optimization**: Adam Optimizer (\(\eta = 0.001\)), Binary Cross-Entropy Loss.

---

## 📊 Ethical Machine Learning Framework

This project incorporates the responsible AI tenets outlined in modern environmental computing:
- **Data Transparency & Integrity**: Explicit handling and disclosure of sensor dropouts and noise.
- **Environmental Impact Awareness**: Minimizing computational carbon footprint through efficient, lightweight architectures suitable for edge IoT microcontrollers.
- **Fairness in Public Health Alerting**: Calibrating sensitivity/recall thresholds to avoid false-negative alerts in densely populated residential zones.

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/Efxn-spec/Environmental-Air-Quality-ANN.git
cd Environmental-Air-Quality-ANN
pip install -r requirements.txt
```

### Model Training & Evaluation

```python
from src.model import create_ann_model, preprocess_sensor_data
import pandas as pd

# Load dataset
df = pd.read_csv("AirQualityUCI.csv", sep=";")
X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_sensor_data(df, target_col="target")

# Initialize and train ANN
model = create_ann_model(input_dim=X_train.shape[1])
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32
)
```

---

## 📂 Repository Structure

```text
├── docs/
│   └── group_assignment_report.docx   # Academic coursework report and literature review
├── src/
│   └── model.py                       # ANN topology, training pipeline, and preprocessing
├── requirements.txt                   # Required Python libraries
├── .gitignore
└── README.md
```

---

## 👥 Authors

- **Ahmad Irfan Johan Bin Mazlan** (A24AI0008) - [LinkedIn](https://www.linkedin.com/in/ahmad-irfan-johan-bin-mazlan-5b583a377) | [Email](mailto:irfanjohan990@gmail.com)
- Amil Hakim Bin Anuar (A24AI0014)
- Nurul Asyiqin Binti Shukor (A24AI0080)
- **Institution**: Faculty of Artificial Intelligence (FAI), Universiti Teknologi Malaysia (UTM)
- **Course**: SAIA 2113 Machine Learning
