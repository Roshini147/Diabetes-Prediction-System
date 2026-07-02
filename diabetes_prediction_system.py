"""
Diabetes Prediction System
============================
Technologies: Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, ipywidgets

Description:
    Logistic Regression model to predict diabetes using the Pima Indians
    Diabetes Dataset. Includes data preprocessing, exploratory data
    analysis, visualization, model evaluation, and an interactive
    website-style prediction interface (built for Google Colab).

Author: <Your Name>
Usage:
    - Upload/open this file in Google Colab (File > Upload notebook is for
      .ipynb; for a .py file, use "Open notebook > Upload" or just paste
      the code into a new Colab notebook cell by cell, or run:
          !python diabetes_prediction_system.py
      Note: the interactive widget UI (Section 6) requires a live
      IPython/Colab kernel and will not render when run as a plain script.
"""

# =========================================================
# 1. IMPORT LIBRARIES
# =========================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                              classification_report, roc_curve, roc_auc_score)

sns.set(style="whitegrid")


# =========================================================
# 2. LOAD DATASET
# =========================================================
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
           'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

df = pd.read_csv(url, names=columns)
print("First 5 rows of the dataset:")
print(df.head())


# =========================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# =========================================================
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing values (raw):")
print(df.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.show()

# Outcome distribution
plt.figure(figsize=(5, 4))
sns.countplot(x='Outcome', data=df)
plt.title("Diabetes Outcome Distribution (0 = No, 1 = Yes)")
plt.tight_layout()
plt.show()

# Feature distributions
df.hist(figsize=(12, 10), bins=20)
plt.suptitle("Feature Distributions")
plt.tight_layout()
plt.show()


# =========================================================
# 4. DATA PREPROCESSING
# =========================================================
# Some columns have 0s that are biologically impossible (i.e. missing data)
cols_with_zero_invalid = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[cols_with_zero_invalid] = df[cols_with_zero_invalid].replace(0, np.nan)

# Fill missing values with the median of each column
df[cols_with_zero_invalid] = df[cols_with_zero_invalid].fillna(df[cols_with_zero_invalid].median())

X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# =========================================================
# 5. TRAIN & EVALUATE LOGISTIC REGRESSION MODEL
# =========================================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()


# =========================================================
# 6. WEBSITE-STYLE PREDICTION INTERFACE (Google Colab only)
# =========================================================
# This section uses ipywidgets to build an interactive "web form" inside
# a Colab/Jupyter output cell. It requires a live IPython kernel, so it
# is wrapped in a try/except so the rest of the script still runs fine
# if executed as a plain .py file outside of Colab/Jupyter.
try:
    import ipywidgets as widgets
    from IPython.display import display, HTML

    style = {'description_width': '150px'}
    layout = widgets.Layout(width='350px')

    preg = widgets.IntSlider(value=1, min=0, max=17, description='Pregnancies:', style=style, layout=layout)
    glucose = widgets.IntSlider(value=120, min=0, max=200, description='Glucose:', style=style, layout=layout)
    bp = widgets.IntSlider(value=70, min=0, max=140, description='BloodPressure:', style=style, layout=layout)
    skin = widgets.IntSlider(value=20, min=0, max=100, description='SkinThickness:', style=style, layout=layout)
    insulin = widgets.IntSlider(value=80, min=0, max=850, description='Insulin:', style=style, layout=layout)
    bmi = widgets.FloatSlider(value=25.0, min=0, max=70, step=0.1, description='BMI:', style=style, layout=layout)
    dpf = widgets.FloatSlider(value=0.5, min=0.0, max=2.5, step=0.01, description='PedigreeFunc:', style=style, layout=layout)
    age = widgets.IntSlider(value=30, min=1, max=100, description='Age:', style=style, layout=layout)

    submit_btn = widgets.Button(description="🔍 Predict", button_style='success',
                                 layout=widgets.Layout(width='200px', height='40px'))
    output_box = widgets.Output()

    title_html = widgets.HTML("""
    <div style="background:#2c3e50;padding:20px;border-radius:10px 10px 0 0;">
      <h2 style="color:white;text-align:center;margin:0;">🩺 Diabetes Prediction Portal</h2>
      <p style="color:#bdc3c7;text-align:center;margin:5px 0 0 0;">
         Enter patient details to check diabetes risk
      </p>
    </div>
    """)

    form_box = widgets.VBox(
        [preg, glucose, bp, skin, insulin, bmi, dpf, age, submit_btn],
        layout=widgets.Layout(border='1px solid #ddd', padding='20px',
                               border_radius='0 0 10px 10px', background_color='#f9f9f9')
    )

    def on_submit(b):
        output_box.clear_output()
        input_data = np.array([[preg.value, glucose.value, bp.value, skin.value,
                                 insulin.value, bmi.value, dpf.value, age.value]])
        input_scaled = scaler.transform(input_data)
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1] * 100

        with output_box:
            if pred == 1:
                color = "#e74c3c"
                result_text = "⚠️ High Risk of Diabetes"
            else:
                color = "#27ae60"
                result_text = "✅ Low Risk of Diabetes"

            display(HTML(f"""
            <div style="margin-top:15px;padding:20px;border-radius:10px;
                        background:{color};color:white;text-align:center;
                        box-shadow:0 4px 8px rgba(0,0,0,0.2);">
                <h3 style="margin:0;">{result_text}</h3>
                <p style="margin:5px 0 0 0;font-size:16px;">
                    Predicted Probability: {prob:.2f}%
                </p>
            </div>
            """))

    submit_btn.on_click(on_submit)

    display(widgets.VBox([title_html, form_box, output_box],
                          layout=widgets.Layout(width='420px', margin='0 auto')))

except ImportError:
    print("\n[Info] ipywidgets/IPython not available — skipping interactive UI. "
          "Run this script inside Google Colab or Jupyter to see the prediction portal.")
