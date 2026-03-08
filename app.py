@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Receive JSON data from the frontend
        data = request.get_json()
        
        # 2. Extract the 6 features from the JSON
        # Ensure these keys ('age', 'sbp', etc.) match your frontend input
        features = [
            float(data['Age']),
            float(data['SystolicBP']),
            float(data['DiastolicBP']),
            float(data['BS']),
            float(data['BodyTemp']),
            float(data['HeartRate'])
        ]
        
        # 3. Reshape and predict
        final_features = [np.array(features)]
        prediction = model.predict(final_features)
        
        # 4. Map the numerical result to a text label
        # (Assuming 0: Low, 1: Mid, 2: High - adjust based on your Colab training)
        risk_map = {0: "Low Risk", 1: "Mid Risk", 2: "High Risk"}
        result = risk_map.get(int(prediction[0]), "Unknown")
        
        return jsonify({'prediction': result})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400