from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

model = pickle.load(open("model/spam_model.pkl", "rb"))
tfidf = pickle.load(open("model/tfidf.pkl", "rb"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form.get('message')

    if not message:
        return render_template(
            'index.html',
            prediction="Please enter an email message"
        )

    cleaned = clean_text(message)
    vector = tfidf.transform([cleaned])

    prediction = model.predict(vector)[0]
    probabilities = model.predict_proba(vector)

    spam_prob = round(probabilities[0][1] * 100, 2)
    ham_prob = round(probabilities[0][0] * 100, 2)

    result = "Spam 🚫" if prediction == 1 else "Not Spam ✅"

    return render_template(
        'index.html',
        prediction=result,
        spam_prob=spam_prob,
        ham_prob=ham_prob
    )

if __name__ == "__main__":
    app.run(debug=True)
