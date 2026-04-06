from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the model and preprocessing artifacts
model = joblib.load('model.joblib')
artifacts = joblib.load('preprocessing_artifacts.joblib')

scaler = artifacts['scaler']
model_features = artifacts['features']
num_cols = artifacts['num_cols']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from request
        data = request.get_json()
        
        # Convert to DataFrame
        df_input = pd.DataFrame([data])
        
        # 1. Data Cleaning
        # Convert TotalCharges to numeric
        if 'TotalCharges' in df_input.columns:
            df_input['TotalCharges'] = pd.to_numeric(df_input['TotalCharges'], errors='coerce').fillna(0.0)
        
        # 2. One-hot Encoding
        # We need to match the feature columns used during training
        df_encoded = pd.get_dummies(df_input)
        
        # Add missing columns with 0s
        for col in model_features:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Reorder columns to match the training set
        df_encoded = df_encoded[model_features]
        
        # 3. Scaling
        df_encoded[num_cols] = scaler.transform(df_encoded[num_cols])
        
        # 4. Prediction
        prediction = model.predict(df_encoded)
        probability = model.predict_proba(df_encoded)[0][1]
        
        result = "Churn" if prediction[0] == 1 else "No Churn"
        
        return jsonify({
            'prediction': result,
            'probability': round(float(probability), 4),
            'status': 'success'
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'status': 'error'}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)
