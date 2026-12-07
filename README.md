# 💳 Customer Churn Prediction Using Artificial Neural Networks (ANN)

<p align="center">
  <b>A Deep Learning Project for Predicting Bank Customer Churn</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-orange" />
  <img src="https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

## 📌 Project Overview

Customer retention is one of the major challenges faced by banking institutions. Losing existing customers can affect revenue, profitability, and long-term business growth.

This project focuses on developing a **Customer Churn Prediction model using an Artificial Neural Network (ANN)** to identify whether a bank customer is likely to leave the bank or continue using its services.

The model learns patterns from historical customer information, including credit scores, age, geographical location, account balance, product usage, and other banking-related attributes.

Using Deep Learning techniques with TensorFlow and Keras, the project demonstrates how an ANN can be applied to a real-world binary classification problem.

The primary objective is to understand the complete workflow of building a neural network, starting from data exploration and preprocessing to model training, prediction, and performance evaluation.

---

## 🎯 Project Objectives

- Understand and explore customer-related banking data.
- Perform data cleaning and preprocessing.
- Convert categorical features into numerical representations using One-Hot Encoding.
- Split the dataset into training and testing subsets.
- Apply feature scaling using StandardScaler.
- Build an Artificial Neural Network using TensorFlow and Keras.
- Train the neural network using the Adam optimizer.
- Predict customer churn probabilities.
- Convert predicted probabilities into binary class labels using a threshold.
- Evaluate the model using classification accuracy.
- Visualize training and validation performance.

---

## 📂 Dataset Information

The project uses the **Credit Card Customer Churn Prediction** dataset available on Kaggle.

**Dataset:** Credit Card Customer Churn Prediction

**Source:** [Kaggle Dataset](https://www.kaggle.com/datasets/rjmanoj/credit-card-customer-churn-prediction)

The dataset contains information about 10,000 bank customers and 14 original columns.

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
| Tenure | Number of years the customer has been associated with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Estimated salary of the customer |
| Exited | Target variable indicating whether the customer left the bank |

### Target Variable

The target column is `Exited`.

- `0` → Customer stays with the bank.
- `1` → Customer leaves the bank (churn).

The original dataset contains:

- Total customers: 10,000
- Customers who stayed: 7,963
- Customers who exited: 2,037

This makes the task a binary classification problem.

---

## 🛠️ Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Data preprocessing, splitting, and evaluation |
| TensorFlow | Deep Learning framework |
| Keras | Building and training the ANN |
| Jupyter Notebook | Interactive development environment |

---

## ⚙️ Project Workflow

The project follows a structured machine learning pipeline.

### 1. Data Loading and Exploration

The dataset is loaded into a Pandas DataFrame.

Initial exploration is performed to understand:

- Dataset dimensions.
- Column names and data types.
- Basic information about the dataset.
- Duplicate records.
- Distribution of the target variable.
- Distribution of categorical features such as Geography and Gender.

### 2. Data Cleaning

Three columns are removed from the dataset:

- `RowNumber`
- `CustomerId`
- `Surname`

These columns are excluded because they do not provide meaningful predictive information for the churn classification task.

After removing these columns, the dataset contains 11 columns.

### 3. One-Hot Encoding

Machine learning models require numerical input.

However, the dataset contains categorical features such as `Geography` and `Gender`.

To convert these categorical values into numerical representations, One-Hot Encoding is applied using Pandas.

```python
df = pd.get_dummies(
    df,
    columns=['Geography', 'Gender'],
    drop_first=True
)
```

The `drop_first=True` parameter removes the first category from each encoded feature to avoid redundant dummy variables.

### 4. Train-Test Split

The dataset is divided into input features (X) and the target variable (y).

```python
X = df.drop(columns=['Exited'])
y = df['Exited']
```

The dataset is split into:

- 80% Training Data
- 20% Testing Data

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=1
)
```

The training dataset is used to train the neural network, while the testing dataset is used to evaluate its performance on unseen data.

### 5. Feature Scaling

Feature scaling is performed using `StandardScaler`.

It standardizes the numerical features so that they have approximately:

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

- One input layer.
- Two hidden layers.
- One output layer.

### Model Architecture

| Layer | Number of Neurons | Activation Function |
|---|---:|---|
| Input Layer | 11 | ReLU |
| Hidden Layer 1 | 11 | ReLU |
| Hidden Layer 2 | 11 | ReLU |
| Output Layer | 1 | Sigmoid |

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

**Loss Function: Binary Crossentropy**

Used to calculate the difference between actual binary labels and predicted probabilities.

**Optimizer: Adam**

An adaptive optimization algorithm that updates the network weights during training to minimize the loss function.

**Evaluation Metric: Accuracy**

Measures the proportion of correctly classified predictions.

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
| Epochs | 100 |
| Validation Split | 20% |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Training Data | 80% of original dataset |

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

A threshold of 0.5 is used to convert probabilities into binary predictions.

```python
import numpy as np

y_pred = np.where(y_log > 0.5, 1, 0)
```

The classification logic is:

- Probability greater than 0.5 → Customer is predicted to churn (1).
- Probability less than or equal to 0.5 → Customer is predicted to stay (0).

---

## 📊 Model Evaluation

The model's performance is evaluated using Accuracy Score.

```python
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
```

Accuracy measures how many predictions were correct compared to the total number of predictions.

The notebook also visualizes training and validation loss and accuracy across epochs.

### Training and Validation Loss

The loss graph helps observe how the model's prediction error changes during training.

### Training and Validation Accuracy

The accuracy graph helps monitor how the model's classification performance changes over time.

These visualizations provide insight into the learning behavior of the neural network and can help identify potential overfitting or underfitting.

---

## 📈 Results and Observations

The notebook evaluates the trained ANN on the test dataset and calculates its classification accuracy.

The training history also provides:

- Training loss across epochs.
- Validation loss across epochs.
- Training accuracy across epochs.
- Validation accuracy across epochs.

**Note:** The exact test accuracy should be updated here after running the complete notebook. Avoid reporting an estimated or unverified result.

---

## 📊 Model Training Performance

The following graphs illustrate the training performance of the Artificial Neural Network (ANN) model over multiple epochs.

### 1. Accuracy Curve

This graph shows how the model's accuracy changes during training and validation.

![Accuracy Curve]([images/accuracy_curve.png](https://i.ibb.co/nNXwx5dc/Accuracy.png))

### 2. Loss Curve

This graph illustrates how the training and validation loss change over multiple epochs.

![Loss Curve]([images/loss_curve.png](https://i.ibb.co/nNXwx5dc/Accuracy.png))

<p align="center">
  <a href="https://imgbb.com/"><img src="https://i.ibb.co/nNXwx5dc/Accuracy.png" alt="Accuracy" border="0"></a>
  <a href="https://imgbb.com/"><img src="https://i.ibb.co/nNXwx5dc/Accuracy.png" alt="Accuracy" border="0"></a>
</p>

---

## 📁 Project Structure

```text
Customer-Churn-Prediction-ANN/
│
├── customer_churn_prediction.ipynb
│
└── README.md
```

The Jupyter Notebook contains the complete implementation, including data exploration, preprocessing, ANN construction, model training, prediction, and evaluation.

---

## 💻 How to Run This Project

Follow these steps to run the project locally.

### Prerequisites

Make sure Python and Jupyter Notebook are installed.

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

Place `Churn_Modelling.csv` in an appropriate local directory.

Update the CSV file path in the notebook according to your directory structure.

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

Some possible improvements for future versions include:

- Evaluate the model using Precision, Recall, F1-score, and ROC-AUC.
- Generate a confusion matrix to analyze classification errors.
- Experiment with different ANN architectures.
- Perform hyperparameter tuning.
- Investigate class imbalance and suitable handling techniques.
- Experiment with different classification thresholds.
- Save the trained model for future predictions.
- Develop a simple web application for interactive customer churn prediction.

---

## 🎓 Learning Outcome

This project provides practical experience in applying Deep Learning concepts to a real-world business problem.

It helped develop an understanding of how customer data is transformed into a format suitable for neural networks, how an ANN learns through training, and how its predictions can be evaluated using unseen data.

It also demonstrates the importance of data preprocessing, feature scaling, activation functions, loss functions, and optimization algorithms in building a neural network.

---

## 👨‍💻 Author

**Dimpal Baishya**

MCA Student | Aspiring Machine Learning Engineer

- GitHub: [CornHaki](https://github.com/CornHaki)
- LinkedIn: [Dimpal Baishya](https://www.linkedin.com/in/dimpalbaishya/)
- Portfolio: [dimpalbaishya.vercel.app](https://dimpalbaishya.vercel.app/)

---

⭐ If you find this project useful, consider giving the repository a star!
