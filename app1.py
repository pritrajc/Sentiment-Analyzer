from flask import Flask, request, jsonify, render_template
from textblob import TextBlob

# Initialize Flask and tell it to look for HTML files in the current folder (or a 'templates' folder)
app = Flask(__name__, template_folder='templates')

# ==========================================
# 1. YOUR GENETIC ALGORITHM "MODEL" WEIGHTS
# ==========================================
# REPLACE THESE WITH YOUR EXACT GA RESULTS!
BEST_TH1 = -0.1530
BEST_TH2 = 0.2802

# Colors matching your index.html CSS root variables
COLOR_POSITIVE = "#10b981"
COLOR_NEUTRAL = "#eab308"
COLOR_NEGATIVE = "#ef4444"

def apply_fuzzy_rules(text):
    """
    Fuzzy Inference System mapping text to Sentiment, Color, and Confidence.
    """
    # Get continuous score (-1.0 to 1.0)
    polarity = TextBlob(text).sentiment.polarity
    
    # Calculate a "Confidence" percentage (0 to 100)
    # The further the score is from 0, the stronger the sentiment intensity
    confidence_percentage = int(abs(polarity) * 100)
    
    # Apply the GA-Optimized Fuzzy Rules
    if polarity < BEST_TH1:
        return "Negative", COLOR_NEGATIVE, confidence_percentage
    elif polarity <= BEST_TH2:
        # For neutral, we can set a base confidence so the bar doesn't look empty
        neutral_confidence = max(50, confidence_percentage) 
        return "Neutral", COLOR_NEUTRAL, neutral_confidence
    else:
        return "Positive", COLOR_POSITIVE, confidence_percentage

# ==========================================
# 2. ROUTES
# ==========================================
@app.route('/')
def home():
    # Serve your existing UI
    return render_template('index1.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Receive data from your index.html fetch request
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({"error": "No text provided"}), 400
        
    user_text = data['text']
    
    # Run the text through our Genetic-Fuzzy rules
    sentiment, color, confidence = apply_fuzzy_rules(user_text)
    
    # Send back the EXACT JSON format your index.html JS is waiting for
    return jsonify({
        "sentiment": sentiment,
        "color": color,
        "confidence": confidence
    })

if __name__ == '__main__':
    print(f"Starting Genetic-Fuzzy Analyzer with Thresholds: [{BEST_TH1}, {BEST_TH2}]")
    app.run(debug=True, port=5000)