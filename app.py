from flask import Flask, render_template, request, jsonify
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import os

app = Flask(__name__)

# 1. Load the Brain and the Dictionary
print("Loading Model and Tokenizer...")
# Suppress TensorFlow logging for a cleaner terminal
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' 

model = tf.keras.models.load_model('sentiment_lstm_model2.keras')

with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

MAX_LENGTH = 50 

@app.route('/')
def home():
    # Just serve the beautiful HTML page
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Catch the JSON data sent by the JavaScript fetch()
    data = request.get_json()
    user_text = data.get('review_text', '')

    if not user_text:
        return jsonify({'error': 'No text provided'}), 400

    # 2. Preprocess the text
    sequence = tokenizer.texts_to_sequences([user_text])
    padded_sequence = pad_sequences(sequence, maxlen=MAX_LENGTH, padding='post', truncating='post')
    
    # 3. Make the Prediction
    prediction = model.predict(padded_sequence, verbose=0)[0]
    class_index = np.argmax(prediction)
    
    # Calculate confidence (e.g., 95.2)
    confidence = round(float(prediction[class_index]) * 100, 1)
    
    # 4. Map back to UI requirements
    # 0 = Negative, 1 = Neutral, 2 = Positive
    labels = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
    colors = {0: '#ef4444', 1: '#eab308', 2: '#10b981'}

    # 5. Send the result back to the frontend silently!
    return jsonify({
        'sentiment': labels[class_index],
        'confidence': confidence,
        'color': colors[class_index]
    })

if __name__ == '__main__':
    app.run(debug=True)