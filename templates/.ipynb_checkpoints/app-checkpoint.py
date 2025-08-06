from flask import Flask, request, render_template
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Charger le dataset
df = pd.read_csv('dataset_depar_info.csv', encoding='latin1', sep=';')

# Vectorisation
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['Question'])

# Fonction de réponse
def chatbot_response(user_question):
    user_vec = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vec, X)
    idx = similarities.argmax()
    return df['Réponse'].iloc[idx]

# Initialiser Flask
app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    user_input = ""
    response = ""
    if request.method == "POST":
        user_input = request.form["question"]
        response = chatbot_response(user_input)
    return render_template("index.html", response=response, user_input=user_input)

if __name__ == "__main__":
    app.run(debug=True)
