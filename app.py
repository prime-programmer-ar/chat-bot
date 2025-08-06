# app.py
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import spacy
from knowledge_base import knowledge_base
import random
import datetime

# --- Initialize Flask and spaCy ---
app = Flask(__name__)
CORS(app)

try:
    nlp = spacy.load("en_core_web_md")
except OSError:
    print("Spacy model 'en_core_web_md' not found.")
    print("Please run: python -m spacy download en_core_web_md")
    exit()

# Pre-process the knowledge base questions for spaCy
processed_docs = {question: nlp(question) for question in knowledge_base.keys()}

# Fallback responses for when the bot doesn't understand
fallback_responses = [
    "I'm sorry, I don't have an answer for that in my knowledge base. Could you try asking in a different way?",
    "I'm not sure I understand. Can you rephrase your question?",
    "My apologies, I can't seem to find the information you're looking for."
]

@app.route('/')
def welcome():
    """Renders the new welcome page."""
    return render_template('welcome.html')

@app.route('/chat')
def chat_page():
    """Renders the main chat interface page."""
    return render_template('index.html')

@app.route('/get_bot_response', methods=['POST'])
def get_bot_response():
    """Handles the chat logic using spaCy similarity."""
    user_input = request.json.get("message", "").lower()
    if not user_input:
        return jsonify({"response": "Please provide a message."}), 400

    response = ""

    # --- Tier 1: Check for hardcoded commands ---
    if "time" in user_input:
        now = datetime.datetime.now()
        response = f"The current time is {now.strftime('%I:%M %p')}."
    elif "date" in user_input:
        today = datetime.date.today()
        response = f"Today's date is {today.strftime('%B %d, %Y')}."

    # --- Tier 2: spaCy Similarity Logic ---
    if not response:
        user_doc = nlp(user_input)
        max_similarity = 0
        best_match = None

        for question, doc in processed_docs.items():
            if doc.has_vector and user_doc.has_vector:
                similarity = user_doc.similarity(doc)
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_match = question
        
        SIMILARITY_THRESHOLD = 0.65
        if best_match and max_similarity > SIMILARITY_THRESHOLD:
            if isinstance(knowledge_base[best_match], list):
                response = random.choice(knowledge_base[best_match])
            else:
                response = knowledge_base[best_match]
        else:
            response = random.choice(fallback_responses)

    return jsonify({"response": response})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
