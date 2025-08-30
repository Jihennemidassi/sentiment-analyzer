# train.py
import random
import nltk
from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib

# 1) download dataset (first run will fetch data)
nltk.download('movie_reviews')

# 2) load data
fileids = movie_reviews.fileids()
documents = [(movie_reviews.raw(f), movie_reviews.categories(f)[0]) for f in fileids]
random.shuffle(documents)
texts = [preprocess(t) for t, label in documents]
labels = [label for t, label in documents]

# 3) split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re

lemmatizer = WordNetLemmatizer()

def preprocess(text):
    """
    - Lowercase
    - Remove non-alphabetic characters
    - Tokenize
    - Lemmatize
    - Return cleaned text as string
    """
    text = text.lower()  # lowercase
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation/numbers
    tokens = word_tokenize(text)  # split into words
    tokens = [lemmatizer.lemmatize(t) for t in tokens]  # lemmatize
    return ' '.join(tokens)

# 4) vectorize
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.8, ngram_range=(1,2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5) train
clf = MultinomialNB()
clf.fit(X_train_tfidf, y_train)

# 6) evaluate
y_pred = clf.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 7) save model + vectorizer
joblib.dump((vectorizer, clf), "sentiment_model.joblib")
print("Saved model to sentiment_model.joblib")




