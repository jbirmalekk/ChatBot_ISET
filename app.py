from flask import Flask, render_template, request, redirect, url_for, session, jsonify, send_from_directory, send_file
import os
import pandas as pd
import string
import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from werkzeug.utils import secure_filename
import PyPDF2
import numpy as np
from collections import defaultdict
import easyocr
from PIL import Image
import speech_recognition as sr
import tempfile
import uuid
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from io import BytesIO
from langdetect import detect
from deep_translator import GoogleTranslator


# Initialiser Flask
app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'txt', 'pdf', 'png', 'jpg', 'jpeg', 'gif', 'webm', 'wav'}

# Mock user database
users = {}
conversation_history = defaultdict(list)
shared_conversations = {}
pdf_contents = defaultdict(str)
pdf_questions = []
image_questions = []

# Initialize EasyOCR reader for French
reader = easyocr.Reader(['fr'])
recognizer = sr.Recognizer()
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Stop-words et stemmers pour plusieurs langues
stop_words = {
    "french": set(stopwords.words("french")),
    "english": set(stopwords.words("english")),
    "arabic": set(stopwords.words("arabic"))
}
stemmer = {
    "french": SnowballStemmer("french"),
    "english": SnowballStemmer("english"),
    "arabic": None
}

def tokenize_and_clean(text, lang="french"):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    lang = lang if lang in stop_words else "french"
    filtered = [stemmer[lang].stem(word) for word in tokens if word not in stop_words[lang]] if stemmer[lang] else tokens
    return tokens, filtered

def preprocess(text, lang="french"):
    _, filtered = tokenize_and_clean(text, lang)
    return " ".join(filtered)

# Traduction des réponses
def translate_response(response, target_lang):
    if target_lang == "fr":
        return response
    try:
        translator = GoogleTranslator(source='fr', target=target_lang)
        translated = translator.translate(response)
        return translated if translated else response
    except Exception as e:
        print(f"Erreur de traduction : {e}")
        return response

# Charger dataset
try:
    df = pd.read_csv('dataset_depar_info.csv')
except FileNotFoundError:
    print("Erreur : dataset_depar_info.csv introuvable")
    df = pd.DataFrame(columns=['Question', 'Reponse'])

df.columns = df.columns.str.strip()
df.columns = df.columns.str.normalize('NFKD').str.encode('ascii', errors='ignore').str.decode('utf-8')

if 'Categorie' not in df.columns:
    default_categories = [
        'inscription', 'inscription', 'informations', 'responsable',
        'contact', 'contact', 'contact', 'infos', 'presentation', 'formation',
        'formation', 'formation', 'formation', 'enseignants', 'cours', 'cours',
        'cours', 'passage', 'emploi_du_temps', 'infrastructure', 'etudiants',
        'depots', 'laboratoires', 'stage', 'stage', 'stage', 'PFE', 'PFE', 'PFE',
        'PFE', 'master', 'licence', 'supports', 'projets', 'stage', 'evaluation',
        'reclamation', 'resultats', 'clubs', 'clubs', 'clubs', 'calendrier',
        'ressources', 'attestation', 'salutation'
    ]
    categories = default_categories + ['autre'] * (len(df) - len(default_categories))
    df['Categorie'] = categories

df['Processed_Question'] = df['Question'].apply(lambda x: preprocess(x, "french"))

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
X = vectorizer.fit_transform(df['Processed_Question'])
y = df['Categorie']

# Modèles
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
svm_model = SVC()
svm_model.fit(X_train, y_train)
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)
knn_model = NearestNeighbors(n_neighbors=1, metric="cosine")
knn_model.fit(X)

# Évaluation des modèles
y_pred_svm = svm_model.predict(X_test)
print("Évaluation SVM :")
print(classification_report(y_test, y_pred_svm, zero_division=0))

y_pred_nb = nb_model.predict(X_test)
print("Évaluation Naive Bayes :")
print(classification_report(y_test, y_pred_nb, zero_division=0))

def evaluate_cosine(X_test, y_test):
    correct = 0
    for i in range(X_test.shape[0]):
        vec = X_test[i]
        sims = cosine_similarity(vec, X)
        idx = np.argmax(sims)
        predicted = y.iloc[idx]
        if predicted == y_test.iloc[i]:
            correct += 1
    return correct / len(y_test)

def evaluate_knn(X_test, y_test):
    correct = 0
    for i in range(X_test.shape[0]):
        vec = X_test[i]
        _, indices = knn_model.kneighbors(vec)
        predicted = y.iloc[indices[0][0]]
        if predicted == y_test.iloc[i]:
            correct += 1
    return correct / len(y_test)

print("Accuracy Cosine Similarity :", evaluate_cosine(X_test, y_test))
print("Accuracy KNN :", evaluate_knn(X_test, y_test))

intent_responses = df.groupby('Categorie')['Reponse'].first().to_dict()

def svm_response(user_input, lang="french"):
    user_clean = preprocess(user_input, lang)
    user_vec = vectorizer.transform([user_clean])
    intent = svm_model.predict(user_vec)[0]
    return intent_responses.get(intent, "Je n'ai pas compris votre intention.")

def nb_response(user_input, lang="french"):
    user_clean = preprocess(user_input, lang)
    user_vec = vectorizer.transform([user_clean])
    intent = nb_model.predict(user_vec)[0]
    return intent_responses.get(intent, "Je n'ai pas compris votre intention.")

def knn_response(user_input, lang="french"):
    user_clean = preprocess(user_input, lang)
    user_vec = vectorizer.transform([user_clean])
    _, indices = knn_model.kneighbors(user_vec)
    return df['Reponse'].iloc[indices[0][0]]

def cosine_response(user_input, lang="french"):
    user_clean = preprocess(user_input, lang)
    user_vec = vectorizer.transform([user_clean])
    similarities = cosine_similarity(user_vec, X)
    idx = similarities.argmax()
    score = similarities[0, idx]
    short_question = len(user_input.strip().split()) <= 2
    threshold = 0.1 if short_question else 0.3
    print(f"[DEBUG] Score de similarité pour '{user_input}' : {score:.4f} (seuil: {threshold})")
    if score > threshold:
        return df['Reponse'].iloc[idx]
    else:
        return "Désolé, je n’ai pas compris votre question."



def extract_text_from_pdf(file_path):
    text = ""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Erreur lors de la lecture du PDF: {str(e)}")
        return None
    return text

def process_file(filename, file_path):
    global pdf_questions
    if filename.endswith('.pdf'):
        text = extract_text_from_pdf(file_path)
        if text:
            pdf_contents[filename] = text
            questions = [q.strip() for q in text.split('\n') if q.strip().endswith('?')]
            if not questions:
                questions = re.findall(r'([^\.!?]*\?)', text)
                questions = [q.strip() for q in questions if q.strip()]
            pdf_questions = questions
            if questions:
                return f"PDF traité avec succès. {len(questions)} question(s) détectée(s). Vous pouvez maintenant demander la réponse à une question du PDF."
            else:
                return "PDF traité, mais aucune question détectée."
        return "Erreur lors du traitement du PDF."
    elif filename.endswith('.txt'):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
                return cosine_response(content, "french")
        except Exception as e:
            return f"Erreur de lecture du fichier : {str(e)}"
    return f"Fichier reçu : {filename}"

def get_pdf_response(user_input, pdf_content, lang="french"):
    pdf_processed = preprocess(pdf_content, "french")
    pdf_vec = vectorizer.transform([pdf_processed])
    user_processed = preprocess(user_input, lang)
    user_vec = vectorizer.transform([user_processed])
    similarity = cosine_similarity(user_vec, pdf_vec)[0][0]
    if similarity > 0.3:
        sentences = pdf_content.split('.')
        relevant_sentences = []
        for sentence in sentences:
            if any(word in sentence.lower() for word in user_input.lower().split()):
                relevant_sentences.append(sentence.strip())
        if relevant_sentences:
            return " ".join(relevant_sentences[:3])
        return "Je n'ai pas trouvé d'information spécifique à votre question dans le PDF."
    return "Je n'ai pas trouvé d'information pertinente dans le PDF pour répondre à votre question."

def extract_questions_from_image(image_path, lang='fr'):
    try:
        results = reader.readtext(image_path, detail=0, paragraph=True)
        text = " ".join(results)
        print(f"Texte brut extrait de l'image : {text}")
        text = text.replace('\r', '\n').replace('\n\n', '\n')
        questions = [q.strip() for q in text.split('\n') if q.strip().endswith('?')]
        if not questions:
            questions = re.findall(r'([^\.!?]*\?)', text, re.MULTILINE)
            questions = [q.strip() for q in questions if q.strip()]
        print(f"Questions détectées : {questions}")
        return questions
    except Exception as e:
        print(f"Erreur OCR image avec EasyOCR : {e}")
        return []

def process_image(filename):
    try:
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        global image_questions
        image_questions = extract_questions_from_image(image_path, lang='fr')
        if image_questions:
            return f"Image traitée avec succès. {len(image_questions)} question(s) détectée(s). Vous pouvez maintenant demander la réponse à une question de l'image."
        else:
            return "Image traitée, mais aucune question détectée."
    except Exception as e:
        return f"Erreur lors du traitement de l'image : {str(e)}"

def process_audio(audio_file):
    try:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
            audio_file.save(temp_audio.name)
            with sr.AudioFile(temp_audio.name) as source:
                audio_data = recognizer.record(source)
                text = recognizer.recognize_google(audio_data, language='fr-FR')
        os.unlink(temp_audio.name)
        print(f"Texte transcrit de l'audio : {text}")
        return process_message(text)
    except sr.UnknownValueError:
        return "Désolé, je n'ai pas compris le message vocal."
    except sr.RequestError as e:
        return f"Erreur lors de la transcription : {str(e)}"
    except Exception as e:
        return f"Erreur lors du traitement de l'audio : {str(e)}"

def process_message(message):
    try:
        detected_lang = detect(message)
        print(f"Langue détectée : {detected_lang}")
    except:
        detected_lang = "fr"
    lang_map = {"fr": "fr", "en": "en", "ar": "ar"}
    target_lang = lang_map.get(detected_lang, "fr")
    if message.strip().lower() in ["repond au question", "reponds aux questions", "répond aux questions", "répond au question", "repond aux questions"] and pdf_questions:
        results = []
        for q in pdf_questions:
            processed_pdf_q = preprocess(q, "fr")
            user_vec = vectorizer.transform([processed_pdf_q])
            similarities = cosine_similarity(user_vec, X)
            idx = similarities.argmax()
            if similarities[0, idx] > 0.3:
                answer = df['Reponse'].iloc[idx]
                translated_answer = translate_response(answer, target_lang)
                results.append(f"Question : {q}\nRéponse : {translated_answer}")
            else:
                no_answer_msg = translate_response("Désolé, aucune réponse trouvée dans la base de données.", target_lang)
                results.append(f"Question : {q}\nRéponse : {no_answer_msg}")
        return "\n\n".join(results)
    elif message.strip().lower() in ["donne moi la reponse", "c quoi la reponse", "c'est quoi la reponse", "quelle est la reponse", "quelle est la réponse"] and pdf_questions:
        last_pdf_question = pdf_questions[-1]
        processed_pdf_q = preprocess(last_pdf_question, "fr")
        user_vec = vectorizer.transform([processed_pdf_q])
        similarities = cosine_similarity(user_vec, X)
        idx = similarities.argmax()
        if similarities[0, idx] > 0.3:
            answer = df['Reponse'].iloc[idx]
            return translate_response(answer, target_lang)
        else:
            return translate_response("Désolé, aucune réponse trouvée dans la base de données pour la question du PDF.", target_lang)
    elif message.strip().lower() in ["donne moi la reponse", "c quoi la reponse", "c'est quoi la reponse", "quelle est la reponse", "quelle est la réponse"] and image_questions:
        last_image_question = image_questions[-1]
        processed_image_q = preprocess(last_image_question, target_lang)
        user_vec = vectorizer.transform([processed_image_q])
        similarities = cosine_similarity(user_vec, X)
        idx = similarities.argmax()
        if similarities[0, idx] > 0.3:
            answer = df['Reponse'].iloc[idx]
            return translate_response(answer, target_lang)
        else:
            return translate_response("Désolé, aucune réponse trouvée dans la base de données pour la question de l'image.", target_lang)
    else:
        if pdf_contents:
            pdf_responses = []
            for pdf_name, pdf_content in pdf_contents.items():
                pdf_response = get_pdf_response(message, pdf_content, target_lang)
                if pdf_response != "Je n'ai pas trouvé d'information pertinente dans le PDF pour répondre à votre question.":
                    translated_response = translate_response(pdf_response, target_lang)
                    pdf_responses.append(f"Dans {pdf_name}: {translated_response}")
            if pdf_responses:
                return "\n".join(pdf_responses)
            else:
                response = cosine_response(message, target_lang)
                return translate_response(response, target_lang)
        else:
            response = cosine_response(message, target_lang)
            return translate_response(response, target_lang)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    if 'user' in session:
        return redirect(url_for('welcome'))
    return render_template('login.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        if email in users and users[email]['password'] == password:
            session['user'] = email
            return redirect(url_for('welcome'))
        return render_template('login.html', error='Email ou mot de passe incorrect.')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        if not (username and email and password and confirm_password):
            return render_template('signup.html', error='Veuillez remplir tous les champs.')
        if password != confirm_password:
            return render_template('signup.html', error='Les mots de passe ne correspondent pas.')
        if email in users:
            return render_template('signup.html', error='Cet email est déjà utilisé.')
        users[email] = {'username': username, 'password': password}
        session['user'] = email
        return redirect(url_for('welcome'))
    return render_template('signup.html')

@app.route('/welcome')
def welcome():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('welcome.html')

@app.route('/chatbot')
def chatbot_page():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('chatbot.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/chat', methods=['POST'])
def chat():
    if 'user' not in session:
        return jsonify({'error': 'Non connecté'}), 401
    message = request.form.get('message')
    file = request.files.get('file')
    image = request.files.get('image')
    audio = request.files.get('audio')
    response = {'messages': []}
    user_email = session['user']
    detected_lang = "fr"
    if message:
        try:
            detected_lang = detect(message)
            detected_lang = "en" if detected_lang == "en" else "fr"
        except:
            detected_lang = "fr"
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        response['messages'].append({'content': f'Fichier importé : {filename}', 'isUser': True})
        bot_response = process_file(filename, file_path)
        translated_response = translate_response(bot_response, detected_lang)
        response['messages'].append({'content': f'Bot: {translated_response}', 'isUser': False})
        conversation_history[user_email].append({'content': f'Fichier importé : {filename}', 'isUser': True})
        conversation_history[user_email].append({'content': f'Bot: {translated_response}', 'isUser': False})
    if image and allowed_file(image.filename):
        filename = secure_filename(image.filename)
        image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        image.save(image_path)
        image_url = url_for('static', filename=f'uploads/{filename}')
        response['messages'].append({'content': image_url, 'isUser': True, 'isImage': True})
        bot_response = process_image(filename)
        translated_response = translate_response(bot_response, detected_lang)
        response['messages'].append({'content': f'Bot: {translated_response}', 'isUser': False})
        conversation_history[user_email].append({'content': image_url, 'isUser': True, 'isImage': True})
        conversation_history[user_email].append({'content': f'Bot: {translated_response}', 'isUser': False})
    if audio and allowed_file(audio.filename):
        response['messages'].append({'content': 'Message vocal envoyé', 'isUser': True})
        bot_response = process_audio(audio)
        translated_response = translate_response(bot_response, detected_lang)
        response['messages'].append({'content': f'Bot: {translated_response}', 'isUser': False})
        conversation_history[user_email].append({'content': 'Message vocal envoyé', 'isUser': True})
        conversation_history[user_email].append({'content': f'Bot: {translated_response}', 'isUser': False})
    if message:
        response['messages'].append({'content': message, 'isUser': True})
        bot_response = process_message(message)
        translated_response = translate_response(bot_response, detected_lang)
        response['messages'].append({'content': f'Bot: {translated_response}', 'isUser': False})
        conversation_history[user_email].append({'content': message, 'isUser': True})
        conversation_history[user_email].append({'content': f'Bot: {translated_response}', 'isUser': False})
    response['detected_lang'] = detected_lang
    return jsonify(response)

@app.route('/history', methods=['GET'])
def get_history():
    if 'user' not in session:
        return jsonify({'error': 'Non connecté'}), 401
    user_email = session['user']
    return jsonify({'history': conversation_history[user_email]})

@app.route('/generate_pdf', methods=['GET'])
def generate_pdf():
    if 'user' not in session:
        return jsonify({'error': 'Non connecté'}), 401
    user_email = session['user']
    history = conversation_history[user_email]
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    y = 750
    c.setFont("Helvetica", 12)
    for msg in history:
        prefix = "Utilisateur: " if msg['isUser'] else "Bot: "
        content = msg['content']
        if 'isImage' in msg and msg['isImage']:
            content = "[Image: " + content + "]"
        text = f"{prefix}{content}"
        lines = text.split('\n')
        for line in lines:
            if y < 50:
                c.showPage()
                y = 750
                c.setFont("Helvetica", 12)
            c.drawString(50, y, line[:80])
            y -= 20
    c.save()
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name='conversation.pdf', mimetype='application/pdf')

@app.route('/share_conversation', methods=['POST'])
def share_conversation():
    if 'user' not in session:
        return jsonify({'error': 'Non connecté'}), 401
    user_email = session['user']
    conversation_id = str(uuid.uuid4())
    shared_conversations[conversation_id] = conversation_history[user_email]
    share_url = url_for('view_shared_conversation', conversation_id=conversation_id, _external=True)
    return jsonify({'share_url': share_url})

@app.route('/shared/<conversation_id>')
def view_shared_conversation(conversation_id):
    if conversation_id not in shared_conversations:
        return "Conversation non trouvée", 404
    return render_template('shared_conversation.html', history=shared_conversations[conversation_id])

@app.route('/new_conversation', methods=['POST'])
def new_conversation():
    if 'user' not in session:
        return jsonify({'error': 'Non connecté'}), 401
    try:
        user_email = session['user']
        conversation_history[user_email] = []
        return jsonify({'message': 'Nouvelle conversation démarrée'})
    except Exception as e:
        print(f"Erreur dans new_conversation: {str(e)}")
        return jsonify({'error': 'Erreur interne du serveur'}), 500

@app.route('/static/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True)