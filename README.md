<div align="center">

# 📧 Email Spam Detection

**Classifying messages as Spam or Ham with Machine Learning and NLP**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

| 🎯 Accuracy | ✅ Spam Precision | 🔎 Spam Recall | ⚖️ Spam F1 |
|:---:|:---:|:---:|:---:|
| **97.22%** | **0.99** | **0.80** | **0.88** |

[Overview](#-overview) • [Dataset](#-dataset) • [Workflow](#-workflow) • [Results](#-results) • [How to Run](#-how-to-run) • [Usage](#-using-the-saved-model)

</div>

---

## 📖 Overview

This project detects whether a message is **Spam** or **Not Spam (Ham)** using Natural Language Processing. Text is converted to numbers with **TF-IDF**, and a **Multinomial Naive Bayes** classifier is trained on it.

## 🗂 Dataset

- **File:** `data/spam.csv` (SMS Spam Collection, a standard labeled spam/ham text dataset)
- **Size:** 5,572 messages (4,825 ham, 747 spam)
- **Columns:** `v1` = label (`ham` / `spam`), `v2` = message text (3 extra empty columns are dropped)

## 🔄 Workflow

```mermaid
flowchart LR
    A[Load & explore] --> B[Clean & encode] --> C[80/20 split] --> D[TF-IDF] --> E[Naive Bayes] --> F[Evaluate] --> G[Save model]
```

1. Load and explore the dataset
2. Clean the data and select the required columns
3. Encode labels (ham = 0, spam = 1)
4. Stratified train/test split (80% / 20%)
5. TF-IDF vectorization (English stop words, 5,000 features)
6. Train the Multinomial Naive Bayes model
7. Evaluate the model
8. Error analysis
9. Save the trained model and vectorizer

## 📊 Results

Evaluated on a 20% test set (1,115 messages):

| Class | Precision | Recall | F1-score |
|---|:---:|:---:|:---:|
| Ham | 0.97 | 1.00 | 0.98 |
| Spam | 0.99 | 0.80 | 0.88 |

**Confusion matrix**

| | Predicted Ham | Predicted Spam |
|---|:---:|:---:|
| **Actual Ham** | 965 ✅ | 1 ❌ |
| **Actual Spam** | 30 ❌ | 119 ✅ |

> The model almost never flags a normal message as spam (1 false alarm), but it misses about 20% of spam messages.

## 📁 Project Structure

```text
├── notebooks/
│   └── Email_Spam_Detection.ipynb   # full workflow: EDA, training, evaluation
├── data/
│   └── spam.csv                     # dataset
└── models/
    ├── spam_model.pkl               # trained Naive Bayes model
    └── tfidf_vectorizer.pkl         # fitted TF-IDF vectorizer
```

## 🛠 Technologies Used

Python, Pandas, Scikit-learn, Matplotlib, Seaborn, Joblib

## 🚀 How to Run

1. Install the libraries:

   ```bash
   pip install pandas scikit-learn matplotlib seaborn joblib jupyter
   ```

2. Open the notebook from the project folder and run all cells:

   ```bash
   jupyter notebook notebooks/Email_Spam_Detection.ipynb
   ```

   Keep the folder layout as it is, because the notebook reads `../data/spam.csv`.

## 🤖 Using the Saved Model

```python
import joblib

model = joblib.load("models/spam_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")

message = "WINNER!! You have won a prize. Call now to claim your reward!"
prediction = model.predict(tfidf.transform([message]))[0]
print("Spam" if prediction == 1 else "Not Spam")
```

> **Note:** The `.pkl` files depend on the scikit-learn version used to create them. If loading fails, re-run the notebook to regenerate them.

## 🗺 Future Improvements

- [ ] Improve spam recall (class weights, threshold tuning)
- [ ] Compare more models (Logistic Regression, SVM, Random Forest)
- [ ] Deploy as a web application

## 👤 Author

**Prajienkanth B**<br>
B.Tech Artificial Intelligence and Data Science<br>
l
