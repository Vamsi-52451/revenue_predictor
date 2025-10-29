# 💼 Revenue Predictor using Linear Regression  

## 📘 Overview  
This project predicts a company's **annual revenue** based on financial and operational factors such as marketing spend, R&D costs, administration expenses, and number of employees.  
It demonstrates how **machine learning (Linear Regression)** can be used to estimate business performance using data analysis techniques.

---

## 🎯 Objectives  
- Predict company revenue based on various cost and workforce factors.  
- Apply **data preprocessing**, **encoding**, and **feature scaling** techniques.  
- Train and evaluate a **Linear Regression model** using scikit-learn.  
- Create an **interactive command-line interface** for live predictions.

---

## ⚙️ Technologies Used  
- **Python 3.14+**  
- **scikit-learn** – for machine learning and preprocessing  
- **pandas** – for data manipulation  
- **numpy** – for numerical computations  
- **tabulate** – for console output formatting  

---

## 🧾 Dataset Overview  
The dataset `data.csv` contains information about company expenses and their corresponding revenues.

| Feature | Description | Example |
|----------|--------------|----------|
| **Marketing_Spend** | Money spent on marketing campaigns | 150000 |
| **R&D_Spend** | Research and development expenditure | 220000 |
| **Administration_Costs** | Administrative and operational costs | 130000 |
| **Number_of_Employees** | Total employees in the company | 220 |
| **Region** | Geographical business region | Europe |
| **Revenue** | Company annual income (Target variable) | 450000 |

---

### 📊 Sample Data  

| Marketing_Spend | R&D_Spend | Administration_Costs | Number_of_Employees | Region         | Revenue |
|------------------|-----------|----------------------|---------------------|----------------|----------|
| 120000 | 200000 | 120000 | 200 | North America | 400000 |
| 150000 | 220000 | 130000 | 220 | Europe | 450000 |
| 300000 | 500000 | 150000 | 300 | Asia | 800000 |
| 50000  | 100000 | 90000  | 150 | Europe | 200000 |
| 180000 | 250000 | 110000 | 250 | Asia | 500000 |

---

## 🧩 Project Workflow  

1. **Data Loading**  
   - The dataset is loaded using `pandas`.  
   - It can be expanded with more rows for better accuracy.

2. **Data Preprocessing**  
   - **Region** (categorical) → converted using `OneHotEncoder`.  
   - **Numeric features** → standardized using `StandardScaler`.

3. **Model Building**  
   - A **Linear Regression** model is created inside a **Pipeline** for clean preprocessing and prediction flow.

4. **Model Training & Evaluation**  
   - Dataset is split into **train/test** sets.  
   - Model is trained and evaluated using metrics like **MAE**, **RMSE**, and **R² Score**.

5. **Interactive Prediction**  
   - The user can input company details and get an instant revenue prediction through the terminal.

---

## 📈 Model Evaluation Metrics  

| Metric | Description |
|---------|-------------|
| **MAE (Mean Absolute Error)** | Measures average prediction error |
| **RMSE (Root Mean Squared Error)** | Standard deviation of prediction errors |
| **R² Score** | Indicates how well the model explains the data variance |

---

## 🖥️ How to Run  

### 1️⃣ Install Dependencies  
```bash
pip install -r requirements.txt
