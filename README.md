# 🤖 CodeAlpha Data Science Internship — Project Portfolio

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.x-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=for-the-badge)

**A collection of four end-to-end machine learning and data analysis projects  
developed during the CodeAlpha Data Science Internship Program.**

[📺 Watch Presentation Video](#-presentation-video) •
[📁 Project Structure](#-project-structure) •
[🚀 Quick Start](#-quick-start) •
[📊 Results](#-results-summary)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Projects](#-projects)
  - [Task 1 — Iris Flower Classification](#-task-1--iris-flower-classification)
  - [Task 2 — Unemployment Analysis](#-task-2--unemployment-analysis-with-python)
  - [Task 3 — Car Price Prediction](#-task-3--car-price-prediction-with-machine-learning)
  - [Task 4 — Sales Prediction](#-task-4--sales-prediction-using-python)
- [Results Summary](#-results-summary)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Tech Stack](#-tech-stack)
- [Presentation Video](#-presentation-video)
- [Author](#-author)

---

## 🧭 Overview

This repository contains **four complete data science projects** completed as part of the **CodeAlpha Data Science Internship**. Each project follows a professional end-to-end ML workflow:

```
Data Loading → EDA → Preprocessing → Feature Engineering
    → Model Training → Evaluation → Visualization → Insights
```

All projects use **lightweight Python libraries** only — no TensorFlow or heavy frameworks required.

| # | Project | Type | Best Score |
|---|---------|------|------------|
| 1 | Iris Flower Classification | Multi-class Classification | **96.67% Accuracy** |
| 2 | Unemployment Analysis | Exploratory Data Analysis | **8.26% COVID impact quantified** |
| 3 | Car Price Prediction | Regression | **R² = 0.9745** |
| 4 | Sales Prediction | Regression | **R² = 0.9926** |

---

## 📁 Projects

---

### 🌸 Task 1 — Iris Flower Classification

> **Classify Iris flower species using sepal and petal measurements.**

#### Problem Statement
The classic Iris dataset contains **150 samples** across three species — *Iris Setosa*, *Iris Versicolor*, and *Iris Virginica* — each described by four measurements: sepal length, sepal width, petal length, and petal width. The task is to build a classifier that accurately identifies the species of any new flower.

#### Approach
- Loaded and explored the dataset (no missing values, balanced classes)
- Standardized features using `StandardScaler`
- Trained and compared **3 classifiers**: K-Nearest Neighbors, Decision Tree, Gaussian Naive Bayes
- Evaluated using **accuracy score**, **classification report**, and **5-fold cross-validation**

#### Key Results

| Model | Test Accuracy | CV Mean | CV Std |
|-------|-------------|---------|--------|
| K-Nearest Neighbors (k=5) | 93.33% | 96.00% | ±2.49% |
| Decision Tree (depth=4) | 90.00% | 95.33% | ±3.40% |
| **Gaussian Naive Bayes** ✅ | **96.67%** | **95.33%** | **±2.67%** |

#### Visualizations
| Scatter Plots | Confusion Matrix | Model Comparison |
|:---:|:---:|:---:|
| ![scatter](Iris%20Flower%20Classification/iris_scatter_plots.png) | ![cm](Iris%20Flower%20Classification/iris_confusion_matrix.png) | ![compare](Iris%20Flower%20Classification/iris_model_comparison.png) |

#### 💡 Key Insight
> Petal length and petal width are the most discriminative features — Iris Setosa is perfectly separable, while Versicolor and Virginica overlap slightly in the petal space.

#### Run
```bash
cd "Iris Flower Classification"
python3 iris_classification.py
```

---

### 📉 Task 2 — Unemployment Analysis with Python

> **Analyse India's unemployment trends and quantify the COVID-19 economic impact.**

#### Problem Statement
Using two real-world datasets covering monthly unemployment data from all Indian states (2019–2020), this project investigates unemployment rate trends, rural vs urban disparities, and the economic shock caused by the COVID-19 pandemic.

#### Approach
- Loaded and cleaned two datasets (768 + 267 records)
- Parsed dates and created time-series aggregations by state, month, and area
- Shaded COVID-19 lockdown period on trend charts
- Compared **Pre-Covid vs During-Covid** distributions using box plots
- Generated state-wise ranking and rural/urban breakdowns

#### Key Results

| Metric | Value |
|--------|-------|
| Pre-COVID average unemployment | **9.51%** |
| During-COVID average unemployment | **17.77%** |
| COVID impact increase | **+8.26 percentage points** |
| Peak unemployment (single record) | **76.74%** — Puducherry, April 2020 |
| Highest avg state (overall) | **Tripura — 28.35%** |

#### Visualizations
| National Trend | State-wise | Rural vs Urban | COVID Box Plot |
|:---:|:---:|:---:|:---:|
| ![trend](Unemployment%20Analysis/unemployment_national_trend.png) | ![state](Unemployment%20Analysis/unemployment_statewise.png) | ![rural](Unemployment%20Analysis/unemployment_rural_vs_urban.png) | ![box](Unemployment%20Analysis/unemployment_covid_boxplot.png) |

#### 💡 Key Insights
> - The April–May 2020 lockdown caused the sharpest unemployment spike in recent Indian history.
> - Urban unemployment rose far more steeply than rural, as manufacturing and service jobs halted.
> - Tripura, Haryana, and Jharkhand recorded the highest average unemployment rates.

#### Run
```bash
cd "Unemployment Analysis"
python3 unemployment_analysis.py
```

---

### 🚗 Task 3 — Car Price Prediction with Machine Learning

> **Predict the resale selling price of used cars using regression models.**

#### Problem Statement
Using a dataset of 301 used car listings, this project builds regression models to predict the resale price based on features like present market price, car age, kilometers driven, fuel type, transmission, and ownership history.

#### Feature Engineering
| Original Features | Engineered Features |
|---|---|
| Present Price, Year, Driven_kms | **Car Age** = 2024 − Year |
| Fuel Type, Selling Type | **Kms per Year** = Driven_kms / (Car_Age + 1) |
| Transmission, Owner | Encoded categorical variables |

#### Model Comparison

| Model | MAE (₹L) | RMSE (₹L) | R² Score |
|-------|---------|----------|---------|
| Linear Regression | 1.22 | 1.88 | 0.8470 |
| Ridge Regression | 1.22 | 1.88 | 0.8465 |
| Decision Tree | 0.76 | 1.22 | 0.9358 |
| Random Forest | 0.63 | 0.94 | 0.9615 |
| **Gradient Boosting** ✅ | **0.48** | **0.77** | **0.9745** |

#### Visualizations
| Feature Importance | Actual vs Predicted | R² Comparison | Residuals |
|:---:|:---:|:---:|:---:|
| ![fi](Car%20Price/carprice_feature_importance.png) | ![pred](Car%20Price/carprice_actual_vs_predicted.png) | ![r2](Car%20Price/carprice_r2_comparison.png) | ![res](Car%20Price/carprice_residuals.png) |

#### 💡 Sample Prediction
```
Input : Present Price = ₹8.5L | Age = 5 years | 40,000 km | Diesel | Dealer | Manual
Output: Predicted Selling Price = ₹7.38 Lakhs
```

#### Run
```bash
cd "Car Price"
python3 car_price_prediction.py
```

---

### 📈 Task 4 — Sales Prediction using Python

> **Forecast product sales from TV, Radio, and Newspaper advertising spend.**

#### Problem Statement
Using the Advertising dataset (200 records), this project builds regression models to predict sales units from advertising budgets, quantifies the contribution of each channel, and delivers actionable marketing recommendations.

#### Feature Engineering
Beyond the base `TV`, `Radio`, `Newspaper` features, interaction terms were created:
- `TV × Radio`, `TV × Newspaper`, `Radio × Newspaper`
- `Total_Spend`, `TV_share`, `Radio_share`

#### Channel Correlation with Sales

| Channel | Pearson r | Impact |
|---------|-----------|--------|
| **TV** | **0.782** | 🔴 Strongest |
| Radio | 0.576 | 🟡 Moderate |
| Newspaper | 0.228 | 🟢 Weakest |

#### Model Comparison

| Model | MAE | RMSE | R² Score |
|-------|-----|------|---------|
| Linear Regression | 0.433 | 0.599 | 0.9886 |
| Ridge Regression | 0.430 | 0.587 | 0.9891 |
| **Lasso Regression** ✅ | **0.366** | **0.485** | **0.9926** |
| Decision Tree | 0.688 | 0.909 | 0.9738 |
| Random Forest | 0.479 | 0.612 | 0.9881 |

#### Visualizations
| Ad Spend vs Sales | Correlation Heatmap | Actual vs Predicted | Feature Importance |
|:---:|:---:|:---:|:---:|
| ![scatter](Sales%20Prediction/sales_adspend_vs_sales.png) | ![heatmap](Sales%20Prediction/sales_correlation_heatmap.png) | ![pred](Sales%20Prediction/sales_actual_vs_predicted.png) | ![fi](Sales%20Prediction/sales_feature_importance.png) |

#### 💡 Marketing Recommendations
> - **Prioritise TV advertising** — strongest ROI with r = 0.782 correlation to sales.
> - **Radio is a solid secondary channel** — complements TV effectively.
> - **Reduce Newspaper spend** — r = 0.228 shows diminishing returns; reallocate budget to TV/Radio.

#### 💡 Sample Forecast
```
Input : TV = $150k | Radio = $30k | Newspaper = $20k
Output: Predicted Sales = 15.77 units
```

#### Run
```bash
cd "Sales Prediction"
python3 sales_prediction.py
```

---

## 📊 Results Summary

```
╔══════════════════════════════════════════════════════════════════╗
║              CODEALPHA DATA SCIENCE — FINAL RESULTS              ║
╠══════════════════════════╦═══════════════════╦════════════════════╣
║ Task                     ║ Best Model        ║ Score              ║
╠══════════════════════════╬═══════════════════╬════════════════════╣
║ Iris Classification      ║ Gaussian NB       ║ 96.67% Accuracy    ║
║ Unemployment Analysis    ║ EDA / Visual      ║ +8.26% COVID spike ║
║ Car Price Prediction     ║ Gradient Boosting ║ R² = 0.9745        ║
║ Sales Prediction         ║ Lasso Regression  ║ R² = 0.9926        ║
╚══════════════════════════╩═══════════════════╩════════════════════╝
```

---

## 📂 Project Structure

```
Data Science/
│
├── 📁 Iris Flower Classification/
│   ├── Iris.csv                          # Dataset
│   ├── iris_classification.py            # Main script
│   ├── iris_scatter_plots.png            # Output chart
│   ├── iris_confusion_matrix.png         # Output chart
│   └── iris_model_comparison.png         # Output chart
│
├── 📁 Unemployment Analysis/
│   ├── Unemployment in India.csv         # Dataset 1
│   ├── Unemployment_Rate_upto_11_2020.csv# Dataset 2
│   ├── unemployment_analysis.py          # Main script
│   ├── unemployment_national_trend.png   # Output chart
│   ├── unemployment_statewise.png        # Output chart
│   ├── unemployment_rural_vs_urban.png   # Output chart
│   └── unemployment_covid_boxplot.png    # Output chart
│
├── 📁 Car Price/
│   ├── car data.csv                      # Dataset
│   ├── car_price_prediction.py           # Main script
│   ├── carprice_feature_importance.png   # Output chart
│   ├── carprice_actual_vs_predicted.png  # Output chart
│   ├── carprice_r2_comparison.png        # Output chart
│   └── carprice_residuals.png            # Output chart
│
├── 📁 Sales Prediction/
│   ├── Advertising.csv                   # Dataset
│   ├── sales_prediction.py               # Main script
│   ├── sales_adspend_vs_sales.png        # Output chart
│   ├── sales_correlation_heatmap.png     # Output chart
│   ├── sales_actual_vs_predicted.png     # Output chart
│   └── sales_feature_importance.png      # Output chart
│
├── generate_synced_video.py              # Narrated video generator
├── slides.py                             # Slide builder module
├── codealpha_presentation_final.mp4      # ✅ Final presentation video (~4 min)
├── tasks.pdf                             # Original task sheet
└── README.md                             # This file
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas scikit-learn matplotlib imageio imageio-ffmpeg gtts Pillow numpy
```

### Run Individual Projects

```bash
# Task 1 — Iris Classification
cd "Iris Flower Classification" && python3 iris_classification.py

# Task 2 — Unemployment Analysis
cd "Unemployment Analysis" && python3 unemployment_analysis.py

# Task 3 — Car Price Prediction
cd "Car Price" && python3 car_price_prediction.py

# Task 4 — Sales Prediction
cd "Sales Prediction" && python3 sales_prediction.py
```

### Re-generate the Presentation Video

```bash
# Generates a ~4-minute synced narrated video
python3 generate_synced_video.py
```

> **Note:** The video generator requires an internet connection for Google TTS (`gtts`).

---

## 🛠 Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| `pandas` | ≥ 2.0 | Data loading, cleaning, and manipulation |
| `numpy` | ≥ 1.24 | Numerical computation |
| `scikit-learn` | ≥ 1.3 | ML models, preprocessing, evaluation |
| `matplotlib` | ≥ 3.7 | Data visualization and chart generation |
| `Pillow` | ≥ 10.0 | Slide image creation for video |
| `imageio` + `imageio-ffmpeg` | ≥ 2.3 | Video frame rendering |
| `gtts` | ≥ 2.3 | Google Text-to-Speech narration |

> ✅ **No TensorFlow, PyTorch, or heavy deep-learning frameworks used.**

---

## 🎥 Presentation Video

A professionally narrated ~4-minute video presentation is included:

📄 **`codealpha_presentation_final.mp4`** — 1280×720 HD, H.264, AAC audio

The video covers:
- Problem statement for each task
- Methodology and solution walkthrough
- Output charts explained with voice narration
- Key metrics and actionable insights
- Project summary and conclusion

---

## 👤 Author

**CodeAlpha Data Science Intern**

[![CodeAlpha](https://img.shields.io/badge/Internship-CodeAlpha-blue?style=for-the-badge)](https://www.codealpha.tech)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Share_Post-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com)
[![GitHub](https://img.shields.io/badge/GitHub-Repo-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com)

> 📌 Repository naming convention as per CodeAlpha guidelines:  
> `CodeAlpha_IrisFlowerClassification`  
> `CodeAlpha_UnemploymentAnalysis`  
> `CodeAlpha_CarPricePrediction`  
> `CodeAlpha_SalesPrediction`

---

## 📜 License

This project is licensed under the **MIT License** — feel free to use, modify, and distribute.

---

<div align="center">

**Built with ❤️ during the CodeAlpha Data Science Internship**

🌐 [www.codealpha.tech](https://www.codealpha.tech) &nbsp;|&nbsp; 📧 services@codealpha.tech

</div>
