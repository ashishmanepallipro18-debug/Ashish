# 📊 Supermarket Sales — AI Dashboard

> An interactive data dashboard with a Machine Learning-powered customer rating predictor.  
> Built with Python, pandas, Plotly, scikit-learn, and Streamlit.

---

## 🔗 Live Demo
[👉 Click here to view the app]() <!-- Add your Streamlit Cloud URL here after deploying -->

---

## ✨ Features

- **Interactive charts** — sales by product line, city, gender, payment method
- **Time-series trend** — daily revenue over time
- **Summary table** — product line performance at a glance
- **🤖 AI Rating Predictor** — Random Forest model predicts if a customer will leave a high or low rating based on sale details
- **Sidebar filters** — filter all charts by city, product line, and payment method in real time

---

## 🗂 Project Structure

```
ai-dashboard/
├── app.py                  # Main Streamlit web app
├── model.py                # Train & save the ML model
├── explore.py              # Data exploration script
├── supermarket_sales.csv   # Raw dataset (1,000 rows)
├── cleaned_sales.csv       # Processed dataset
├── model.pkl               # Saved trained model
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 🚀 How to Run Locally

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/ai-sales-dashboard.git
cd ai-sales-dashboard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the AI model
```bash
python model.py
```

### 4. Launch the dashboard
```bash
streamlit run app.py
```

Open your browser at **http://localhost:8501** 🎉

---

## 🤖 ML Model Details

| Property | Value |
|----------|-------|
| Algorithm | Random Forest Classifier |
| Library | scikit-learn |
| Features | Branch, City, Customer Type, Gender, Product Line, Payment, Unit Price, Quantity, Total |
| Target | High Rating (≥7) vs Low Rating (<7) |
| Train/Test Split | 80% / 20% |
| Accuracy | ~65–70% |

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10+ | Core language |
| pandas | Data loading and cleaning |
| plotly | Interactive charts |
| scikit-learn | Machine learning model |
| Streamlit | Web dashboard framework |

---

## 📦 Dataset

Synthetic supermarket sales data (1,000 records) based on the [Kaggle Supermarket Sales dataset](https://www.kaggle.com/datasets/aungpyaeap/supermarket-sales).  
Columns include: Branch, City, Customer Type, Gender, Product Line, Unit Price, Quantity, Payment, Rating, and more.

---

## 👤 Author

**[Your Name]**  
IT Diploma · [Your School]  
📧 your@email.com | 🔗 github.com/YOUR_USERNAME

---

*Built as a portfolio project for internship applications.*
