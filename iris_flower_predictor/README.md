# 🌸 Iris Flower Classification — Streamlit App

A modern, beginner-friendly machine learning web app that predicts the species
of an iris flower (**Setosa**, **Versicolor**, **Virginica**) from four
measurements using a **Random Forest Classifier**.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-app-ff4b4b)
![Sklearn](https://img.shields.io/badge/scikit--learn-RandomForest-orange)

---

## ✨ Features

- 🎨 Modern AI-dashboard UI with gradients, rounded cards, glassmorphism
- 🎛️ Sidebar sliders for the four input features
- 🌼 Real-time predicted species + confidence percentage
- 📈 Model accuracy and dataset stats in colorful metric cards
- 📊 Visualizations: Pairplot, Scatter Plot, Feature Importance
- 📂 Dataset preview
- 🖼️ Flower image based on prediction
- 📥 Downloadable prediction report (.txt)
- ℹ️ About section explaining the ML workflow & tech stack

---

## 📁 Project Structure

```
iris-app/
├── app.py                # Streamlit web application
├── dataset_loader.py     # Loads & cleans the Iris dataset
├── train_model.py        # Trains Random Forest and saves model.pkl
├── model.pkl             # Pre-trained model (auto-created on first run)
├── Iris.csv              # Optional dataset (Kaggle format)
├── requirements.txt      # Python dependencies
└── README.md
```

---

## 🚀 Setup & Run Locally

### 1. Navigate to the project folder

```bash
cd iris-app
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model (creates `model.pkl`)

```bash
python train_model.py
```

> If you skip this step, `app.py` will train the model automatically on first launch.

### 5. Launch the Streamlit app

```bash
streamlit run app.py
```

The app will open in your browser at **http://localhost:8501**.

---

## 🧠 How It Works

1. **`dataset_loader.py`** loads the Iris dataset from `Iris.csv` (or falls
   back to scikit-learn's built-in version).
2. **`train_model.py`** splits the data 80/20, trains a
   `RandomForestClassifier(n_estimators=200)`, evaluates accuracy, and
   pickles the trained model + metadata into `model.pkl`.
3. **`app.py`** loads `model.pkl` (cached), takes slider inputs from the
   sidebar, and displays the predicted species, confidence, and visualizations.

---

## 🛠️ Tech Stack

Python · Streamlit · Pandas · NumPy · Matplotlib · Seaborn · Scikit-learn

---

## 📜 License

MIT — free to use for learning and personal projects.
