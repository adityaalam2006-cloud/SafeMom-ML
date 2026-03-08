from flask import Flask, request, jsonify
from flask_cors import CORS  # Important: Allows your frontend to talk to this API
import joblib
import numpy as np

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

# Load the model
model = joblib.load('model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Receive JSON data from the frontend
    data = request.get_json()
    
    # 2. Extract features (adjust these keys to match your frontend input)
    # Example: If your model needs [Age, BMI, BloodPressure]
    features = [data['age'], data['bmi'], data['bp']]
    
    # 3. Convert to 2D array and predict
    final_features = np.array(features).reshape(1, -1)
    prediction = model.predict(final_features)
    
    # 4. Return the result as JSON
    return jsonify({'prediction': int(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)