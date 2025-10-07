from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model saat app start
model_path = 'sleep_model.pkl'
try:
    model = joblib.load(model_path)
    print("Model dimuat berhasil.")
except FileNotFoundError:
    print("Error: sleep_model.pkl tidak ditemukan.")
    model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model belum dimuat. Cek file sleep_model.pkl.'}), 500
    
    try:
        screen_time = float(request.form['screen_time'])
        if screen_time < 0 or screen_time > 240:
            return jsonify({'error': 'Input harus 0-240 menit.'}), 400
        
        X_input = np.array([[screen_time]])
        sleep_duration = model.predict(X_input)[0]
        
        intercept = model.intercept_
        slope = model.coef_[0]
        
        # Tambahan: Kategori dan saran kesehatan berdasarkan durasi tidur
        if sleep_duration < 6:
            health_category = "Kurang Tidur!!! (Risiko Tinggi)"
            health_advice = "⚠️ Peringatan Kesehatan: Durasi tidur di bawah 6 jam dapat menyebabkan kelelahan kronis, penurunan konsentrasi, peningkatan risiko obesitas, penyakit jantung, diabetes tipe 2, dan gangguan mental seperti depresi. Saran: Kurangi screen time, olahraga rutin, dan tidur minimal 7 jam. Konsultasikan dokter jika berlanjut."
        elif sleep_duration >= 7:
            health_category = "Tidur Cukup!!! (Sehat)"
            health_advice = "✅ **Baik!** Durasi tidur 7+ jam mendukung kesehatan optimal: Meningkatkan daya ingat, sistem imun kuat, dan mengurangi stres. Pertahankan kebiasaan ini."
        else:
            health_category = "Tidur Marginal!!! (Perlu Perbaiki)"
            health_advice = "ℹ️ **Saran**: Durasi 6-7 jam cukup untuk bertahan, tapi ideal 7-9 jam untuk dewasa. Kekurangan kronis bisa sebabkan kelelahan dan ganggu produktivitas. Coba kurangi screen time sebelum tidur."
        
        return jsonify({
            'screen_time': screen_time,
            'predicted_sleep': round(sleep_duration, 2),
            'intercept': round(intercept, 2),
            'slope': round(slope, 2),
            'interpretation': f"Prediksi: Dengan {screen_time} menit screen time, durasi tidur ~{round(sleep_duration, 2)} jam. Slope: {round(slope, 3)} jam/menit.",
            'health_category': health_category,
            'health_advice': health_advice
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)
