# SMS Spam Classifier

A simple machine learning project to classify SMS messages as **spam** or **ham** using Python and scikit-learn.  

---

## 📄 Overview

This project demonstrates text classification using **TF-IDF vectorization** and **Multinomial Naive Bayes**.  
The model is trained on a publicly available SMS dataset and evaluated using accuracy, a classification report, and a confusion matrix.  

---

## 🛠️ Features

- Text preprocessing with **TF-IDF vectorization**  
- Classification with **Multinomial Naive Bayes**  
- Train-test split with **stratification**  
- Evaluation metrics: **accuracy**, **precision**, **recall**, **F1-score**  
- **Confusion matrix** visualization  

---

## 💾 Dataset

The dataset is taken from (https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv), with two columns:

- `label`: `"ham"` or `"spam"`  
- `message`: the text content of the SMS  

Labels are encoded as:  
- `ham = 0`  
- `spam = 1`  

---

## ⚙️ Installation

1. Clone the repository:

```bash
git clone https://github.com/yourusername/sms-spam-classifier.git
cd sms-spam-classifier
Install required packages:


pip install pandas scikit-learn matplotlib
🚀 Usage
Run the Python script:


python sms_spam_classifier.py
The script will:

Load and preprocess the dataset

Split the data into training and testing sets

Train the Naive Bayes classifier

Evaluate the model and print results

Plot a confusion matrix

📊 Example Output

Class distribution:
0    0.865
1    0.135

Accuracy: 0.98

Classification Report:
              precision    recall  f1-score   support
Ham           0.98       1.00      0.99       968
Spam          0.98       0.87      0.92       150
(if saved)

🔧 Improvements
Experiment with different classifiers: Logistic Regression, SVM, Random Forest

Tune hyperparameters with GridSearchCV

Explore n-grams and additional text preprocessing

Handle imbalanced datasets using resampling techniques

📚 References
SMS Spam Collection Dataset

scikit-learn documentation

📝 Author
Your Name – Lakshya jain 
(https://github.com/lakshyajainLJ)

---

If you want, I can also **add a section with a project demo GIF or image** for LinkedIn or GitHub to make it more visually appealing. It makes your repo much more engaging.  

Do you want me to do that?