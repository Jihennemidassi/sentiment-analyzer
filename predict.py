# predict.py
import joblib

vectorizer, clf = joblib.load("sentiment_model.joblib")

def predict_review(text):
    X = vectorizer.transform([text])
    pred = clf.predict(X)[0]
    prob = max(clf.predict_proba(X)[0])
    return pred, prob

if __name__ == "__main__":
    print("Type a review and press Enter (type 'quit' to exit).")
    while True:
        txt = input("> ")
        if txt.lower() in ('q','quit','exit'):
            break
        label, confidence = predict_review(txt)
        print(f"Prediction: {label} (confidence {confidence:.2f})\n")
