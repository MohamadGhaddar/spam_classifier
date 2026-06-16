import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

#Load the SMS Spam Collection dataset.
#The dataset contains SMS messages labeled as ham (not spam) or spam.

df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

#Convert text labels into numerical values
#ham = 0, spam = 1

df["label"] = df["label"].map({
    "ham": 0,
    "spam": 1
})

#Split the dataset into training and testing sets.
#80% of the data is used for training and 20% for testing.

X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42
)

#Convert text messages into numerical features.

vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

#train the model using the training data

model = MultinomialNB()

model.fit(X_train_vec, y_train)

#create the function 'predict_message' to predict whether the message is spam or not spam.

def predict_message(message):
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]

    return "SPAM" if prediction == 1 else "NOT SPAM"

print("\nSpam Classifier Ready!")
print("Type a message to check (or 'exit' to quit)\n")

#add interactive interface for custom messages.

while True:
    msg = input("Message: ")

    if msg.lower() == "exit":
        print("Goodbye!")
        break

    print(predict_message(msg))