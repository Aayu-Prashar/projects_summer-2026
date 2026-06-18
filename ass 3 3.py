import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
data = {
    'Feedback': [
        "This product is amazing and works perfectly",
        "Terrible quality, broke on the first day",
        "Excellent build and very helpful support team",
        "Waste of money, do not buy this item",
        "Very enjoyable user experience and elegant design",
        "Disappointed with the performance, completely useless",
        "Brilliant invention, highly recommend to everyone",
        "Poor customer support and defective hardware"
    ],
    'Sentiment': ['Positive', 'Negative', 'Positive', 'Negative', 'Positive', 'Negative', 'Positive', 'Negative']
}
df = pd.DataFrame(data)
print("Dataset Head:")
print(df.head())
X = df["Feedback"]
y = df["Sentiment"]
cv = CountVectorizer()
X_vectorized = cv.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.2, random_state=42)
model = MultinomialNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
new_feedback = ["This purchase is fantastic and wonderful"] 
new_feedback_vector = cv.transform(new_feedback)
prediction = model.predict(new_feedback_vector)
print("\nPrediction:", prediction[0])