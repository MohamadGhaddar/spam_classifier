# SMS Spam Classifier

A beginner machine learning project that classifies SMS messages as spam or not spam using Python and Scikit-learn.

## Features

* Loads and processes the SMS Spam Collection dataset
* Converts text messages into numerical features using CountVectorizer
* Trains a Naive Bayes classifier
* Predicts whether a message is SPAM or NOT SPAM
* Interactive command-line interface for testing custom messages

## Technologies Used

* Python
* Pandas
* Scikit-learn

## Dataset

This project uses the SMS Spam Collection dataset containing 5,574 SMS messages labeled as ham (legitimate) or spam.

## How to Run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Run the program:

```bash
python spam_classifier.py
```

3. Enter a message to classify it as SPAM or NOT SPAM.

## Example

Message: Win a free iPhone now

Output: SPAM

Message: Are we meeting tomorrow?

Output: NOT SPAM