# Text Classification System

## Objective
To build a machine learning model that classifies text messages as spam or non-spam (ham).

## Dataset
SMS Spam Collection dataset containing labeled SMS messages.

## Preprocessing
- Converted text to lowercase
- Removed punctuation and special characters
- Removed stopwords using NLTK

## Feature Engineering
- TF-IDF Vectorization to convert text into numerical features

## Model Used
- Multinomial Naive Bayes  
Chosen because it performs well on text classification tasks and is computationally efficient.

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score

## Results
- Achieved ~95–97% accuracy
- High precision and recall for spam messages

## Libraries Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
