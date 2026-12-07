# 💳 Credit Card Customer Churn Prediction Using Artificial Neural Networks (ANN)

<p align="center">
  <b>A Deep Learning Project for Predicting Bank Customer Churn</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-orange" alt="Deep Learning">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Status">
</p>

## 📌 Project Overview

Customer churn is one of the major challenges faced by banking institutions. Losing existing customers can negatively affect revenue, profitability, and long-term business growth.

This project focuses on developing an **Artificial Neural Network (ANN)** using **TensorFlow and Keras** to predict whether a bank's credit card customer is likely to leave the bank or continue using its services.

The model learns patterns from historical customer information, including credit scores, age, geographical location, account balance, product usage, and other banking-related attributes.

This project demonstrates an end-to-end Deep Learning workflow, starting from data exploration and preprocessing to neural network development, training, prediction, and performance evaluation.

## 🎯 Project Objectives

- Explore and understand customer-related banking data.
- Perform data cleaning and preprocessing.
- Convert categorical features into numerical representations using One-Hot Encoding.
- Split the dataset into training and testing subsets.
- Apply feature scaling using StandardScaler.
- Build an Artificial Neural Network using TensorFlow and Keras.
- Train the neural network using the Adam optimizer.
- Predict customer churn probabilities.
- Convert predicted probabilities into binary class labels.
- Evaluate the model using classification accuracy.
- Visualize training and validation performance.

## 📑 Table of Contents

- [Dataset Overview](#-dataset-overview)
- [Technologies Used](#-technologies-and-libraries-used)
- [Project Workflow](#️-project-workflow)
- [ANN Architecture](#-artificial-neural-network-architecture)
- [Model Training](#-model-training)
- [Making Predictions](#-making-predictions)
- [Model Evaluation](#-model-evaluation)
- [Training Performance Visualization](#-training-performance-visualization)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Key Concepts Learned](#-key-concepts-learned)
- [Future Improvements](#-future-improvements)
- [Learning Outcomes](#-learning-outcomes)
- [Author](#-author)

---

## 📊 Dataset Overview

The project uses the **Credit Card Customer Churn Prediction** dataset available on Kaggle.

- **Dataset:** Credit Card Customer Churn Prediction
- **Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction)
- **File Name:** `Churn_Modelling.csv`
- **Total Records:** 10,000
- **Original Columns:** 14
- **Missing Values:** 0
- **Duplicate Rows:** 0

### Dataset Features

| Feature | Description |
|---|---|
| RowNumber | Record index of the customer |
| CustomerId | Unique customer identification number |
| Surname | Customer's surname |
| CreditScore | Credit score of the customer |
| Geography | Customer's geographical location |
| Gender | Gender of the customer |
| Age | Age of the customer |
| Tenure | Number of years associated with the bank |
| Balance | Customer's account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated salary of the customer |
| Exited | Target variable indicating whether the customer left the bank |

### Target Variable Distribution

The target column is `Exited`, making this a binary classification problem.

- `0` → Customer stays with the bank.
- `1` → Customer leaves the bank (churn).

The original dataset contains:

| Category | Count | Percentage |
|---|---:|---:|
| Stayed (0) | 7,963 | 79.63% |
| Churned (1) | 2,037 | 20.37% |
| **Total** | **10,000** | **100%** |

### Categorical Feature Distribution

**Geography**

| Category | Customers |
|---|---:|
| France | 5,014 |
| Germany | 2,509 |
| Spain | 2,477 |

**Gender**

| Category | Customers |
|---|---:|
| Male | 5,457 |
| Female | 4,543 |

---

## 🛠️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Data preprocessing, splitting, scaling, and evaluation |
| TensorFlow | Deep Learning framework |
| Keras | Building and training the ANN |
| Jupyter Notebook | Interactive development environment |

---

## ⚙️ Project Workflow

The project follows a structured Deep Learning pipeline.

### 1. Data Loading and Exploration

The dataset is loaded into a Pandas DataFrame.

Initial exploration is performed to understand:

- Dataset dimensions and column names.
- Data types and basic statistical information.
- Missing values and duplicate records.
- Distribution of the target variable.
- Distribution of categorical features such as Geography and Gender.

### 2. Data Cleaning

Three non-predictive identifier columns are removed:

- `RowNumber`
- `CustomerId`
- `Surname`

These columns are excluded because they do not provide meaningful predictive information for the churn classification task.

After removing these columns, the dataset contains 11 columns, including the target variable.

### 3. One-Hot Encoding

Machine learning models require numerical input. However, the dataset contains categorical features such as `Geography` and `Gender`.

One-Hot Encoding is applied using Pandas:

```python
df = pd.get_dummies(
    df,
    columns=['Geography', 'Gender'],
    drop_first=True
)
```

The `drop_first=True` parameter removes the first category from each encoded feature to avoid redundant dummy variables.

After encoding, the dataset contains **11 input features** and one target variable.

### 4. Train-Test Split

The dataset is divided into input features (`X`) and the target variable (`y`).

```python
X = df.drop(columns=['Exited'])
y = df['Exited']
```

The dataset is split into:

- 80% Training Data – 8,000 samples
- 20% Testing Data – 2,000 samples

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=1
)
```

The training dataset is used to train the neural network, while the testing dataset evaluates its performance on unseen data.

### 5. Feature Scaling

Feature scaling is performed using `StandardScaler`.

It standardizes numerical features so that they have approximately:

- Mean = 0
- Standard Deviation = 1

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler is fitted only on the training data and then applied to both training and testing data.

This prevents data leakage and ensures consistent scaling.

Feature scaling is particularly important for neural networks because features with significantly different numerical ranges can affect the optimization process.

---

## 🧠 Artificial Neural Network Architecture

The project uses a **Feedforward Artificial Neural Network (ANN)** built with the Sequential API of Keras.

The network consists of:

- One input layer with 11 input features.
- Two hidden Dense layers with 11 neurons each.
- One output layer with a single neuron.

### Model Architecture

| Layer | Output Shape | Activation | Parameters |
|---|---|---|---:|
| Input | `(None, 11)` | — | 0 |
| Dense (Hidden Layer 1) | `(None, 11)` | ReLU | 132 |
| Dense (Hidden Layer 2) | `(None, 11)` | ReLU | 132 |
| Dense (Output Layer) | `(None, 1)` | Sigmoid | 12 |
| **Total** | | | **276** |

**Total Trainable Parameters: 276**

### Architecture Explanation

**1. Input Layer**

Receives 11 input features after preprocessing and encoding.

**2. First Hidden Layer**

Contains 11 neurons and uses the ReLU activation function to introduce non-linearity.

**3. Second Hidden Layer**

Contains another 11 neurons with ReLU activation to learn more complex patterns from the input data.

**4. Output Layer**

Contains one neuron with a Sigmoid activation function.

The Sigmoid function produces a probability between 0 and 1, representing the likelihood of customer churn.

### Model Implementation

```python
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

model = Sequential()

model.add(Dense(11, activation='relu', input_dim=11))
model.add(Dense(11, activation='relu'))
model.add(Dense(1, activation='sigmoid'))
```

---

## ⚡ Model Compilation

The neural network is compiled using the following configuration:

```python
model.compile(
    loss='binary_crossentropy',
    optimizer='Adam',
    metrics=['accuracy']
)
```

### Compilation Configuration

| Component | Purpose |
|---|---|
| Loss Function: Binary Crossentropy | Measures the difference between actual labels and predicted probabilities |
| Optimizer: Adam | Updates network weights to minimize the loss |
| Evaluation Metric: Accuracy | Measures the proportion of correctly classified predictions |

---

## 🚀 Model Training

The ANN is trained using the training dataset.

```python
history = model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    validation_split=0.2
)
```

### Training Configuration

| Parameter | Value |
|---|---|
| Model | Sequential ANN |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Epochs | 100 |
| Validation Split | 20% of training data |
| Classification Threshold | 0.5 |

During training:

- The network learns patterns from the training data.
- The optimizer updates the model weights.
- Training loss and accuracy are monitored.
- Validation loss and accuracy are recorded to observe performance on validation data.

---

## 🔮 Making Predictions

After training, the model predicts churn probabilities for the testing dataset.

```python
y_log = model.predict(X_test_scaled)
```

Since the output layer uses the Sigmoid activation function, each prediction represents a probability between 0 and 1.

### Classification Threshold

A threshold of `0.5` is used to convert probabilities into binary predictions.

```python
import numpy as np

y_pred = np.where(y_log > 0.5, 1, 0)
```

The classification logic is:

- Probability greater than 0.5 → Customer is predicted to churn (`1`).
- Probability less than or equal to 0.5 → Customer is predicted to stay (`0`).

---

## 📈 Model Evaluation

The model is evaluated on the unseen test dataset containing 2,000 customer records.

### Evaluation Results

| Metric | Accuracy / Loss |
|---|---:|
| Training Accuracy (Epoch 100) | 86.78% |
| Training Loss (Epoch 100) | 0.3196 |
| Validation Accuracy (Epoch 100) | 85.62% |
| Validation Loss (Epoch 100) | 0.3504 |
| **Test Set Accuracy** | **86.10%** |

The model achieved **86.10% accuracy** on the unseen test dataset.

### Results and Observations

- The model learned customer churn patterns through the training process.
- Training and validation accuracy reached similar levels by the final epoch.
- The test accuracy indicates that the trained ANN correctly classified approximately 86.1% of the test samples.
- The difference between training and validation performance is relatively small, although further evaluation is required to understand generalization and classification errors fully.

**Note:** Accuracy alone does not provide a complete picture of performance, particularly because the target classes are imbalanced. Precision, recall, F1-score, and a confusion matrix would provide additional insights.

---

## 📉 Training Performance Visualization

Matplotlib is used to visualize the model's learning behavior across all 100 epochs.

The notebook includes two important visualizations:

### 1. Training and Validation Accuracy

The accuracy curve displays how training and validation accuracy change across epochs.

It helps monitor the model's classification performance during training.

<a href="https://imgbb.com/"><img src="https://i.ibb.co/nNXwx5dc/Accuracy.png" alt="Accuracy" border="0"></a>

### 2. Training and Validation Loss

The loss curve illustrates how training and validation loss change throughout the training process.

It helps observe whether the model is learning effectively and identify possible overfitting or underfitting.

<a href="https://imgbb.com/"><img src="https://i.ibb.co/twqzzSVx/Loss.png" alt="Loss" border="0"></a>

> **Note:** Place your actual graph images inside the `images` folder using the filenames `accuracy_curve.png` and `loss_curve.png`. Update the paths above if your filenames are different.

---

## 📁 Project Structure

```text
Customer-Churn-Prediction-ANN/
│
├── images/
│   ├── accuracy_curve.png
│   └── loss_curve.png
│
├── customer_churn_prediction.ipynb
│
└── README.md
```

The Jupyter Notebook contains the complete implementation, including data exploration, preprocessing, ANN construction, model training, predictions, evaluation, and visualization.

---

## 💻 Getting Started

Follow these steps to run the project locally.

### Prerequisites

Make sure Python 3.x and Jupyter Notebook are installed.

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Customer-Churn-Prediction-ANN.git
```

### 2. Navigate to the Project Directory

```bash
cd Customer-Churn-Prediction-ANN
```

### 3. Install Required Libraries

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow jupyter kagglehub
```

### 4. Download the Dataset

Download the dataset from Kaggle:

[Credit Card Customer Churn Prediction Dataset](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction)

Place `Churn_Modelling.csv` in the appropriate local directory.

Update the CSV file path in the notebook according to your directory structure if necessary.

### 5. Run Jupyter Notebook

```bash
jupyter notebook
```

Open `customer_churn_prediction.ipynb` and execute the cells sequentially.

---

## 🔍 Key Concepts Learned

Through this project, the following concepts are explored:

- Data Exploration and Analysis
- Data Cleaning
- Categorical Feature Encoding
- One-Hot Encoding
- Training and Testing Data Splitting
- Feature Scaling and Standardization
- Artificial Neural Networks
- Feedforward Neural Networks
- Activation Functions (ReLU and Sigmoid)
- Forward Propagation
- Binary Crossentropy
- Gradient-Based Optimization
- Adam Optimizer
- Model Training and Validation
- Probability-Based Classification
- Classification Threshold
- Model Evaluation
- Training and Validation Visualization

---

## 🚧 Future Improvements

Although the ANN achieved 86.10% test accuracy, several improvements can be explored to gain a better understanding of its predictive performance.

### 1. Detailed Evaluation Metrics

Evaluate the model using:

- Confusion Matrix
- Precision
- Recall
- F1-Score
- ROC-AUC Score

These metrics can provide a better understanding of how effectively the model identifies customers who are likely to churn.

### 2. Regularization

Introduce techniques such as:

- Dropout layers
- Early Stopping

These can help reduce overfitting and improve generalization.

### 3. Hyperparameter Tuning

Experiment with different:

- Hidden layer sizes
- Number of hidden layers
- Learning rates
- Batch sizes
- Classification thresholds

### 4. Class Imbalance Handling

Investigate techniques such as:

- Class Weights
- Random Oversampling
- SMOTE (Synthetic Minority Over-sampling Technique)

These methods can help improve the model's ability to identify the minority churn class.

### 5. Model Comparison

Compare the ANN against traditional machine learning algorithms, such as:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM

This comparison can help determine which approach performs better on structured customer data.

### 6. Model Deployment

Save the trained model and develop a simple web application that allows users to enter customer information and receive churn predictions.

---

## 🎓 Learning Outcomes

This project provides practical experience in applying Deep Learning concepts to a real-world business problem.

It helped develop an understanding of:

- How raw customer data is cleaned and transformed into numerical input.
- Why categorical encoding and feature scaling are important.
- How an Artificial Neural Network learns patterns through training.
- How activation functions, loss functions, and optimizers contribute to neural network learning.
- How predicted probabilities are converted into binary classifications.
- How training, validation, and testing performance are evaluated.

---

## 👨‍💻 Author

**Dimpal Baishya**

MCA Student | Aspiring Machine Learning Engineer

- GitHub: [CornHaki](https://github.com/CornHaki)
- LinkedIn: [Dimpal Baishya](https://www.linkedin.com/in/dimpalbaishya/)
- Portfolio: [dimpalbaishya.vercel.app](https://dimpalbaishya.vercel.app/)

---

⭐ If you find this project useful, consider giving the repository a star!
