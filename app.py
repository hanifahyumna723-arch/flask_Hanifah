from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load model dan scaler yang sudah didownload
models = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Mengambil pilihan model dari dropdown
        model_choice = request.form.get('model')
        
        # Mengambil data input dari form HTML
        pregnancies = int(request.form['Pregnancies'])
        glucose = int(request.form['Glucose'])
        blood_pressure = int(request.form['BloodPressure'])
        skin_thickness = int(request.form['SkinThickness'])
        insulin = int(request.form['Insulin'])
        bmi = float(request.form['BMI'])
        dpf = float(request.form['DiabetesPedigreeFunction'])
        age = int(request.form['Age'])
        
        # Bungkus data menjadi DataFrame agar urutan kolomnya sesuai
        data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
                            columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
        
        # Lakukan transformasi data menggunakan scaler
        data_scaled = scaler.transform(data)
        
        # Tentukan model yang dipakai (0 = Decision Tree, 1 = SVM)
        if model_choice == 'decision_tree':
            prediction = models[0].predict(data_scaled)
        else:
            prediction = models[1].predict(data_scaled)
        
        # Menentukan hasil teks prediksi
        result = "Diabetic" if prediction[0] == 1 else "Non-Diabetic"
        return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)