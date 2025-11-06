import joblib
import numpy as np
from flask import Flask, request, render_template

# Load the model and label encoder
model = joblib.load('knn_iris_model.pkl')
le = joblib.load('label_encoder.pkl')

app = Flask(__name__)

# Define the species map for the UI (decoded labels)
species_map = {idx: name for idx, name in enumerate(le.classes_)}


@app.route('/')
def home():
    """Renders the main prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handles the form submission and returns the prediction."""
    try:
        # Get data from form and convert to float
        sepal_length = float(request.form['sepal_length'])
        sepal_width = float(request.form['sepal_width'])
        petal_length = float(request.form['petal_length'])
        petal_width = float(request.form['petal_width'])

        # Create a numpy array for prediction
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

        # Predict the numerical label
        prediction_encoded = model.predict(features)[0]

        # Decode the numerical label to the species name
        prediction_species = species_map[prediction_encoded]

        return render_template('index.html', prediction_text=f'Predicted Iris Species: {prediction_species}')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')


if __name__ == "__main__":
    # Ensure you have 'knn_iris_model.pkl' and 'label_encoder.pkl' in the same directory
    app.run(debug=True)