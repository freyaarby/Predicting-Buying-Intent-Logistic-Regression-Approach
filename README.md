# 📈 Predicting Customer Purchase Behavior Using Logistic Regression

A complete classification project that predicts whether a customer will make a purchase after seeing an advertisement.  
This repository demonstrates a full ML workflow: EDA, preprocessing, model training (Logistic Regression), evaluation, and interpretation.

**Source code (local path):** `/mnt/data/prediksi_daya_beli_konsumen_berdasarkan_iklan_melalui_klasifikasi_naive_bayes.py`

---

## ✨ Project Overview
This project aims to classify consumer purchase decisions (Purchased = 0/1) based on demographic features such as **Gender**, **Age**, and **EstimatedSalary**.  
Using **Logistic Regression**—a simple, interpretable linear model—we evaluate how well basic features explain purchasing behavior and provide actionable insights for targeted marketing.



## 📁 Dataset
- **Name:** Social Network Ads  
- **Shape:** ~400 rows × 5 columns  
- **Columns:**
  - `User ID` — unique identifier
  - `Gender` — Male / Female
  - `Age` — numeric
  - `EstimatedSalary` — numeric
  - `Purchased` — target (0 = No, 1 = Yes)

(If using the CSV locally: place it under `dataset/Social_Network_Ads.csv`.)



## 🔧 Data Preprocessing
Typical preprocessing steps included:
1. Remove irrelevant columns (e.g., `User ID`)  
2. Handle duplicates and missing values  
3. Encode categorical variables (One-Hot / Label Encoding for `Gender`)  
4. Feature scaling (StandardScaler on `Age`, `EstimatedSalary`)  
5. Train-test split (stratified)  
6. Optional: handle class imbalance (class weights, resampling, or threshold tuning)



## 🔎 Exploratory Data Analysis (EDA)
Key explorations:
- Scatter plot of `Age` vs `EstimatedSalary` colored by `Purchased`  
- Distribution and boxplots for numeric features  
- Class balance check (often imbalanced: more 0 than 1)  
- Correlation checks and basic feature importance

**Typical insight:** buyers tend to be relatively older and have higher estimated salary.



## 🤖 Modeling — Logistic Regression
Why Logistic Regression?
- Simple, fast, and interpretable
- Good baseline for binary classification
- Outputs probability scores (useful for thresholding & business decisions)

