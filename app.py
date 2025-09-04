from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the pickled models
model = pickle.load(open('rf_final.pkl', 'rb'))
transformer = pickle.load(open('kms_present_transformer.pkl', 'rb'))
encoder = pickle.load(open('leave_one_out_encoder.pkl', 'rb'))

@app.route('/', methods=['GET'])
def Home():
    return render_template('index.html')

@app.route('/prediksi', methods=['GET'])
def prediksi_page():
    return render_template('prediksi.html')

@app.route("/predict", methods=['POST'])
def predict():
    if request.method == 'POST':
        # Retrieve input features from the form
        Merk = request.form['vehicle_name']
        d = pd.DataFrame({'Merk': [Merk]})
        
        # Encoding car name
        encode = encoder.transform(d['Merk'])
        Merk = encode['Merk']

        Tahun = int(request.form['Tahun'])
        Usia = 2024 - Tahun

        harga_saat_ini = float(request.form['harga_saat_ini'])
        Kilometer = int(request.form['Kilometer'])

        # Transforming the kms and present value
        transform = transformer.transform([[Kilometer, harga_saat_ini]])
        Kilometer = transform[0][0]
        harga_saat_ini = transform[0][1]

        Tipe_penjual = request.form['Tipe_penjual']
        Tipe_penjual_Private = 1 if Tipe_penjual == 'Private' else 0

        Transmisi = request.form['Transmisi']
        Transmisi_Manual = 1 if Transmisi == 'Manual' else 0

        # Ensure all features are of float type
        prediction = model.predict([[float(Merk), float(Tipe_penjual_Private), float(Transmisi_Manual), float(Kilometer), float(harga_saat_ini), float(Usia)]])
        output = round(prediction[0], 2)

       # Calculate the prediction range
        lower_bound = round(prediction[0] - 18.308061595351, 2)
        upper_bound = round(prediction[0] + 18.308061595351, 2)

        if lower_bound < 0:
            return render_template('prediksi.html', prediction_texts="Maaf! Anda tidak dapat menjual kendaraan ini.")
        else:
            return render_template('prediksi.html', prediction_text=f"Harga mobil ini sekitar {output} juta rupiah (range: {lower_bound} juta rupiah hingga {upper_bound} juta rupiah)")

    else:
        return render_template('prediksi.html')

if __name__ == "__main__":
    app.run(debug=True)
