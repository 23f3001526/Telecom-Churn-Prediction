from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved pipeline (contains both preprocessing + model)
model = joblib.load("mini_model.pkl")

@app.route('/')
def home():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = {
            'Gender': request.form['Gender'],
            'Senior Citizen': request.form['Senior_Citizen'],  # No int() here
            'Tenure Months': float(request.form['Tenure_Months']),
            'Monthly Charges': float(request.form['Monthly_Charges'])
        }

        df = pd.DataFrame([data])

        prediction = model.predict(df)[0]
        result = "Churn: Yes (1)" if prediction == 1 else "Churn: No (0)"
        prob = model.predict_proba(df)[0][1] * 100  # probability of churn (class 1)

        
        result = f"Churn: {'Yes (1)' if prediction == 1 else 'No (0)'} — Probability: {prob:.2f}%"

        return render_template('result.html', prediction=result)

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
