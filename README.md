# Sentiment Analyzer

![UI Screenshot](screenshot.png)

A Flask-based sentiment analysis web app built with a lightweight genetic-fuzzy model and TextBlob. It classifies input text as Positive, Neutral, or Negative and returns a confidence score in a modern UI.

## Features

- Flask backend with `/predict` API
- TextBlob sentiment scoring
- Genetic-fuzzy threshold logic for sentiment labels
- Interactive HTML interface
- Local deployment on port 5000

## Files

- `app1.py` — working Flask app using TextBlob
- `app.py` — Deep Learning version (requires TensorFlow compatibility)
- `requirements.txt` — required Python packages
- `templates/` — HTML files for the user interface

## Setup

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python app1.py
   ```
4. Open `http://127.0.0.1:5000` in your browser.

## Notes

- `app1.py` is the recommended entry point because the current environment has TensorFlow/NumPy compatibility issues with `app.py`.
- If you want to use `app.py`, install a TensorFlow-compatible environment and the required model files.
