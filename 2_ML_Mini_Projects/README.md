# 📊 Applied Machine Learning & Data Science Mini-Projects

This directory contains a curated collection of standalone machine learning projects. While my core research focuses on hardware-in-the-loop ML simulations, these projects demonstrate my foundational capabilities in Exploratory Data Analysis (EDA), predictive modeling, and statistical evaluation across diverse datasets.

---

## 📁 Project Directory

### 1. [Facebook Marketplace Analysis](./Facebook_Marketplace)
An analytical dive into social commerce data to uncover engagement patterns and listing optimizations.
* **Objective:** Perform extensive Data Engineering and Exploratory Data Analysis (EDA) on marketplace listings.
* **Key Skills:** Pandas data wrangling, Seaborn/Plotly visualizations, correlation matrices, and handling missing/categorical data.

### 2. [Sales Prediction Model](./Sales_Prediction)
A regression-based predictive model designed to forecast product sales based on historical advertising spend across multiple channels (TV, Radio, Newspaper).
* **Objective:** Build a robust forecasting tool to optimize marketing budget allocation.
* **Algorithms Used:** Multiple Linear Regression, Ridge/Lasso Regularization.
* **Evaluation Metrics:** R-squared ($R^2$), Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).

### 3. [Wine Quality Classification](./Wine_Quality_Classification)
A supervised learning classification project that predicts the quality rating of wine based on its physicochemical tests (e.g., pH, citric acid, alcohol content).
* **Objective:** Identify the core chemical drivers of high-quality wine and build a system capable of grading new samples.
* **Algorithms Used:** Random Forest Classifier, Decision Trees, and Support Vector Machines (SVM).
* **Key Skills:** Principal Component Analysis (PCA) for dimensionality reduction, hyperparameter tuning, and precision-recall evaluation.

---

## ⚙️ General Setup & Execution
Each project folder is self-contained. To run the analysis for a specific project:
1. Navigate into the target project folder.
2. Ensure the required `.csv` data files are placed within the `data/` sub-directory (Note: large datasets are ignored via `.gitignore`).
3. Launch the respective Jupyter Notebook (`.ipynb`) to view the complete code, visualizations, and model training steps.