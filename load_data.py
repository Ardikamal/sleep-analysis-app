import pandas as pd

# Memuat dataset
df = pd.read_csv('sleep_data.csv')  # Ganti dengan path file yang sesuai

# Menampilkan nama-nama kolom
print("Nama Kolom:")
print(df.columns.tolist())

# Menampilkan baris pertama
print("\nBaris Pertama:")
print(df.head(1))

# Info tambahan: Ukuran dataset
print(f"\nUkuran Dataset: {df.shape[0]} baris, {df.shape[1]} kolom")
