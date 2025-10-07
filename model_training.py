import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
import os

# Fungsi untuk memuat atau mensimulasikan dataset
def load_or_simulate_data(file_path='sleep_data.csv'):
    if os.path.exists(file_path):
        # Load dataset asli dari Kaggle (asumsi kolom: 'Date', 'Sleep Time', 'Wake Time', 'Sleep Duration (hours)', dll.)
        df = pd.read_csv(file_path)
        print("Dataset asli dimuat. Nama kolom:", df.columns.tolist())
        
        # Asumsi kolom Y: 'Sleep Duration (hours)' (jika nama berbeda, sesuaikan)
        if 'Sleep Duration (hours)' not in df.columns:
            # Hitung Y dari Sleep Time dan Wake Time jika ada
            if 'Sleep Time' in df.columns and 'Wake Time' in df.columns:
                df['Sleep Time'] = pd.to_datetime(df['Sleep Time'])
                df['Wake Time'] = pd.to_datetime(df['Wake Time'])
                df['Sleep Duration (hours)'] = (df['Wake Time'] - df['Sleep Time']).dt.total_seconds() / 3600
                df['Sleep Duration (hours)'] = df['Sleep Duration (hours)'].clip(lower=0)  # Hindari negatif
        
        y_col = 'Sleep Duration (hours)'
    else:
        # Simulasi dataset jika file tidak ada (berdasarkan deskripsi Kaggle: ~50+ hari data)
        print("File dataset tidak ditemukan. Menggunakan data simulasi.")
        np.random.seed(42)
        n_samples = 100  # Simulasi 100 sampel
        # Y: Durasi tidur (jam), normal distribusi mean 7 jam, std 1.5
        y = np.random.normal(7, 1.5, n_samples).clip(4, 10)  # Clip ke 4-10 jam
        # X: Durasi layar (menit), korelasi negatif dengan Y (semakin lama X, semakin pendek Y)
        x = 120 - 10 * y + np.random.normal(0, 20, n_samples)  # Simulasi korelasi negatif
        x = x.clip(0, 180)  # 0-180 menit
        df = pd.DataFrame({
            'Date': pd.date_range(start='2021-01-01', periods=n_samples),
            'Screen Time (minutes)': x,  # X
            'Sleep Duration (hours)': y  # Y
        })
        y_col = 'Sleep Duration (hours)'
    
    # Tambahkan X jika tidak ada di dataset asli
    if 'Screen Time (minutes)' not in df.columns:
        print("Menambahkan kolom X sintetis (Screen Time).")
        np.random.seed(42)
        # Simulasi X dengan korelasi negatif ke Y
        x = 120 - 10 * df[y_col] + np.random.normal(0, 20, len(df))
        x = np.clip(x, 0, 180)
        df['Screen Time (minutes)'] = x
    
    # Pembersihan data: Hapus missing values dan outliers
    df = df.dropna()
    df = df[(df[y_col] >= 4) & (df[y_col] <= 12)]  # Filter durasi tidur realistis
    df = df[(df['Screen Time (minutes)'] >= 0) & (df['Screen Time (minutes)'] <= 240)]
    
    print(f"Dataset setelah pembersihan: {df.shape[0]} baris, {df.shape[1]} kolom")
    print(df.head())
    
    return df, y_col

# Load data
df, y_col = load_or_simulate_data()

# Variabel
X = df[['Screen Time (minutes)']].values  # X: 2D array untuk sklearn
Y = df[y_col].values

# Split data: 80% train, 20% test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Bangun model regresi linear
model = LinearRegression()
model.fit(X_train, Y_train)

# Prediksi dan evaluasi
Y_pred_train = model.predict(X_train)
Y_pred_test = model.predict(X_test)

mse_train = mean_squared_error(Y_train, Y_pred_train)
r2_train = r2_score(Y_train, Y_pred_train)
mse_test = mean_squared_error(Y_test, Y_pred_test)
r2_test = r2_score(Y_test, Y_pred_test)

print("\nHasil Evaluasi Model:")
print(f"Train - MSE: {mse_train:.2f}, R²: {r2_train:.2f}")
print(f"Test - MSE: {mse_test:.2f}, R²: {r2_test:.2f}")
print(f"Intercept (β0): {model.intercept_:.2f}")
print(f"Slope (β1): {model.coef_[0]:.2f} (penurunan tidur per menit screen time)")

# Visualisasi scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(X, Y, alpha=0.6, label='Data Aktual')
plt.plot(X, model.predict(X), color='red', label='Garis Regresi')
plt.xlabel('Durasi Layar Ponsel (menit)')
plt.ylabel('Durasi Tidur (jam)')
plt.title('Regresi Linear: Tidur vs. Layar Ponsel')
plt.legend()
plt.grid(True)
plt.savefig('regression_plot.png')  # Simpan plot untuk Flask
plt.show()

# Simpan model
joblib.dump(model, 'sleep_model.pkl')
print("\nModel disimpan sebagai 'sleep_model.pkl'")
