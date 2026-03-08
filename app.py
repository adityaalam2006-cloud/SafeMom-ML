from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

# 1. DEFINE THE APP FIRST (This fixes the NameError)
app = Flask(__name__)
CORS(app)

# 2. LOAD YOUR MODEL
model = joblib.load('model.pkl')

# 3. NOW DEFINE THE ROUTES
@app.route('/')
def home():
    return {"status": "SafeMom API is Live"}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Order must match your training data!
        features = [
            float(data['Age']),
            float(data['SystolicBP']),
            float(data['DiastolicBP']),
            float(data['BS']),
            float(data['BodyTemp']),
            float(data['HeartRate'])
        ]
        
        final_features = [np.array(features)]
        prediction = model.predict(final_features)
        
        risk_map = {0: "Low Risk", 1: "Mid Risk", 2: "High Risk"}
        result = risk_map.get(int(prediction[0]), "Unknown")
        
        return jsonify({'prediction': result})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)