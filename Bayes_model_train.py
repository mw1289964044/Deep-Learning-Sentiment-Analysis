import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn import metrics
import joblib

df = pd.read_csv("dataset/train01.csv", encoding='utf-8')
df = df.sample(frac=1.0).reset_index(drop=True)

x = df['reviews']  # Independent variable
y = df['sentiments']  # Dependent variable

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)  # Split the dataset into training and testing sets

# Bag-of-words model
bow_vectorizer = CountVectorizer(max_df=0.80, min_df=2)

# Naive Bayes model
Nb = MultinomialNB()
pipe = make_pipeline(bow_vectorizer, Nb)
pipe.fit(x_train, y_train)

y_pred = pipe.predict(x_test)  # Predict

# Combine the prediction results with the test data
test_results = x_test.to_frame()  # Convert x_test to DataFrame
test_results['actual'] = y_test  # Add actual label column
test_results['predicted'] = y_pred  # Add predicted result column

# Print the first few rows of the test results
print(test_results.head())

# Evaluate the model
print(metrics.classification_report(y_test, y_pred))

# Save the model
joblib.dump(pipe, 'Bayes.pkl')



