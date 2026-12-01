# 🧪 ML Lab – Intelligent Prediction & Analysis System

**An Interactive Machine Learning Laboratory for Prediction, Analysis and Visualization**

ML Lab is an interactive, end-to-end Machine Learning application developed as an academic capstone project. It provides a practical environment where students can explore datasets, perform data preprocessing, train machine learning models, analyze predictions and visualize results through an interactive dashboard.

The application combines Python, Streamlit, Scikit-learn, Pandas, NumPy and Plotly with a modern dark-themed research-studio interface.

---

## 🚀 Key Features

### 1. Dataset Explorer
- Load built-in datasets from Scikit-learn.
- Upload custom CSV datasets.
- Preview dataset records.
- Automatically identify numerical and categorical columns.
- View dataset dimensions and descriptive statistics.
- Analyze missing values, duplicate records and feature relationships.

### 2. Data Preprocessing
- Handle missing values using mean, median or mode strategies.
- Remove duplicate records.
- Apply Label Encoding.
- Apply One-Hot Encoding.
- Perform Standardization (Z-score).
- Perform Min-Max Normalization.
- Compare dataset information before and after transformations.

### 3. Supervised Learning
Implement and experiment with the following algorithms:

- Linear Regression
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree Classification

Features:
- Select input features and target variables.
- Configure train-test splitting.
- Train actual Scikit-learn models.
- Generate predictions.
- Display actual versus predicted values.
- View model evaluation metrics.
- Download prediction results as CSV files.

### 4. Regression Analysis

Implements Linear Regression for predicting continuous numerical values.

Evaluation metrics:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

Includes actual-versus-predicted visualizations and regression analysis.

### 5. Logistic Regression

Implements Logistic Regression for classification tasks.

Features:
- Predicted class probabilities.
- Adjustable classification threshold for binary classification.
- Confusion matrix.
- Accuracy, Precision, Recall and F1-score.
- Interactive sigmoid function visualization.

### 6. Unsupervised Learning

Implemented algorithms:
- K-Means Clustering
- Hierarchical (Agglomerative) Clustering

Features:
- Select numerical input features.
- Configure the number of clusters.
- Visualize discovered clusters.
- Calculate the Elbow Method.
- Calculate Silhouette Score.
- Display cluster assignments.

### 7. PCA Visualization

Principal Component Analysis (PCA) is used for dimensionality reduction.

Features:
- Transform high-dimensional numerical data into two principal components.
- Visualize data using interactive scatterplots.
- Display explained variance ratio.
- Compare the variance preserved by the components.

### 8. Model Evaluation

Compare multiple machine learning algorithms using appropriate evaluation metrics.

Classification metrics:
- Accuracy
- Precision
- Recall
- F1-score

Regression metrics:
- MAE
- MSE
- RMSE
- R² Score

Clustering metric:
- Silhouette Score

Classification and regression models are evaluated separately to ensure meaningful comparisons.

### 9. ML Concepts

A dedicated learning section explaining the implemented algorithms through:

- Simple definitions.
- Working principles.
- Mathematical concepts and formulas.
- Real-world applications.
- Advantages and disadvantages.
- Appropriate use cases.

### 10. Modern Dashboard Interface

ML Lab features a custom dark research-studio interface with:

- Modern sidebar navigation.
- Animated ambient backgrounds.
- Gradient lighting effects.
- Glass-style interface panels.
- Interactive metric cards.
- Responsive layouts.
- Interactive Plotly charts.
- Animated visual elements.
- Dataset selection and session reset controls.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Frontend and interactive dashboard |
| NumPy | Numerical computations |
| Pandas | Dataset manipulation and analysis |
| Matplotlib | Data visualization library |
| Seaborn | Statistical visualization library |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Plotly | Interactive charts and visualizations |
| SciPy | Scientific computing support |
| HTML & CSS | Custom dashboard styling and visual effects |

---

## 📂 Project Structure

```text
ml-lab/
│
├── app.py
│
├── requirements.txt
├── README.md
│
├── modules/
│   ├── __init__.py
│   ├── helpers.py
│   ├── preprocessing.py
│   ├── supervised.py
│   ├── clustering.py
│   └── evaluation.py
│
├── utils/
│   ├── __init__.py
│   └── visualization.py
│
├── datasets/
│   ├── iris.csv
│   ├── diabetes.csv
│   ├── breast_cancer.csv
│   ├── wine.csv
│   └── README.md
│
└── assets/
    └── dashboard-preview.svg
```

### Architecture Explanation

- **app.py:** Main Streamlit application containing the dashboard, navigation, interface styling and application workflow.
- **helpers.py:** Loads sample datasets, identifies dataset characteristics and performs basic dataset profiling.
- **preprocessing.py:** Handles missing values, duplicate records, categorical encoding and feature scaling.
- **supervised.py:** Implements classification and regression models using Scikit-learn pipelines.
- **clustering.py:** Implements K-Means, Hierarchical Clustering, PCA and the Elbow Method.
- **evaluation.py:** Handles model comparison using appropriate evaluation metrics.
- **visualization.py:** Contains reusable visualization functions.
- **datasets/:** Contains sample CSV datasets.
- **assets/:** Contains project visual assets.

---

## 📊 Available Sample Datasets

ML Lab provides four built-in datasets through Scikit-learn:

| Dataset | ML Task | Description |
|---|---|---|
| Iris | Classification | Classification of iris flower species |
| Breast Cancer | Classification | Classification of breast cancer observations |
| Wine | Classification | Classification of wine categories |
| Diabetes | Regression | Prediction of a continuous diabetes-related target |

Users can also upload their own CSV datasets.

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.10 or newer.
- pip package manager.
- A modern web browser.
- Internet connection for the initial installation of dependencies.

### Step 1: Extract the Project

Download and extract the project ZIP file.

Open the extracted `ml-lab` folder in Visual Studio Code or your preferred code editor.

### Step 2: Open the Terminal

Make sure the terminal is currently inside the project directory:

```powershell
cd path\to\ml-lab
```

### Step 3: Create a Virtual Environment (Recommended)

```powershell
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

Run:

```powershell
python -m pip install -r requirements.txt
```

This installs all required Python libraries.

**Note:** If the dependencies have already been installed in your active Python environment, you do not need to install them again.

### Step 5: Run the Application

Start the Streamlit application using:

```powershell
python -m streamlit run app.py
```

This command launches the ML Lab application locally.

### Step 6: Open in Browser

Once the application starts, open:

http://localhost:8501

The interactive ML Lab dashboard should now be available in your browser.

To stop the application, press `Ctrl + C` in the terminal.

---

## 📈 Machine Learning Workflow

The application follows a practical machine learning workflow:

1. **Data Collection:** Load a built-in dataset or upload a custom CSV file.
2. **Data Exploration:** Inspect the dataset, columns, data types and statistics.
3. **Data Preprocessing:** Handle missing values, duplicates, encoding and scaling.
4. **Feature Selection:** Choose independent variables and the target variable.
5. **Model Training:** Select and train an appropriate machine learning algorithm.
6. **Prediction:** Generate predictions using the trained model.
7. **Evaluation:** Calculate suitable performance metrics.
8. **Visualization:** Analyze results through interactive charts.
9. **Comparison:** Compare compatible algorithms to understand their performance.

---

## 🔬 Implementation & Technical Considerations

- Machine learning algorithms are implemented using Scikit-learn rather than hardcoded predictions.
- Supervised models use a train-test split to evaluate performance on held-out data.
- Numerical and categorical preprocessing is handled using Scikit-learn pipelines during supervised model training.
- Imputation, encoding and scaling are fitted using training data to reduce data leakage.
- Classification and regression use separate evaluation metrics.
- K-Means and Hierarchical Clustering operate without requiring target labels.
- Silhouette Score is calculated only when the clustering result supports a valid score.
- PCA uses standardized numerical features for dimensionality reduction.
- Dataset uploads and transformations operate within the active Streamlit session.

---

## 🎓 Academic Viva Demonstration

The following sequence can be used to demonstrate the project during an academic presentation or viva:

**1. Introduction**
- Explain the purpose of ML Lab.
- Introduce Machine Learning and its major categories.

**2. Dataset Explorer**
- Load the Iris dataset.
- Explain rows, columns, features and target variables.

**3. Data Preprocessing**
- Demonstrate missing-value handling.
- Explain Label Encoding and One-Hot Encoding.
- Demonstrate Standardization and Normalization.

**4. Supervised Learning**
- Train a KNN or Decision Tree model.
- Explain training data, testing data and predictions.
- Show the confusion matrix and classification metrics.

**5. Regression Analysis**
- Load the Diabetes dataset.
- Train Linear Regression.
- Explain MAE, MSE, RMSE and R² Score.

**6. Logistic Regression**
- Explain binary classification.
- Demonstrate probability thresholds and the sigmoid function.

**7. Unsupervised Learning**
- Run K-Means clustering.
- Explain cluster formation, the Elbow Method and Silhouette Score.
- Demonstrate Hierarchical Clustering.

**8. PCA Visualization**
- Explain dimensionality reduction.
- Show the first two principal components and explained variance.

**9. Model Evaluation**
- Compare compatible algorithms.
- Explain why different machine learning tasks require different evaluation metrics.

---

## ⚠️ Limitations

- Uploaded datasets are handled within the active Streamlit session and are not stored in a persistent database.
- The application does not include user authentication or multi-user database management.
- Very large datasets may require additional memory and processing time.
- Adjustable probability thresholding is supported for binary Logistic Regression.
- PCA visualizations display two principal components and may not preserve all information from the original dataset.
- The application is intended for educational experimentation and is not designed as a production decision-making system.

---

## 🎯 Project Objective

The main objective of ML Lab is to provide students with a practical understanding of fundamental Machine Learning algorithms through an interactive environment.

Instead of learning algorithms only through theoretical explanations, students can experiment with real datasets, train models, generate predictions, evaluate performance and understand the results visually.

**ML Lab – Intelligent Prediction & Analysis System**

*Explore. Train. Evaluate. Learn.*

**Developed as an Academic Machine Learning Capstone Project.**