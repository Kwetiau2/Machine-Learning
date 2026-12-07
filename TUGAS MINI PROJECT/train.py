import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Memuat Dataset
df = pd.read_csv('vgsales_cleaned.csv')

features = ['Platform', 'Year', 'Genre', 'Publisher']
df = df.dropna(subset=features + ['Global_Sales']).copy()

# 2. Menentukan Target Kelas ('Rendah' vs 'Tinggi')
# Menggunakan median Global_Sales (0.17 juta unit) sebagai ambang batas
threshold = df['Global_Sales'].median()
df['Sales_Category'] = np.where(
    df['Global_Sales'] >= threshold, 'Tinggi', 'Rendah'
)

X = df[features]
y = df['Sales_Category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocessor (Sesuai spesifikasi model awal)
categorical_features = ['Platform', 'Genre', 'Publisher']
numeric_features = ['Year']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ('num', StandardScaler(), numeric_features),
    ]
)

# 4. Pipeline GradientBoostingClassifier
model_pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        (
            'classifier',
            GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=3,
                subsample=0.8,
                random_state=42,
            ),
        ),
    ]
)

# 5. Pelatihan dan Evaluasi
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)

print(f'Ambang batas Global_Sales: >= {threshold:.2f} juta unit')
print(f'Akurasi Data Uji: {accuracy_score(y_test, y_pred):.4f}\n')
print('Laporan Klasifikasi:')
print(classification_report(y_test, y_pred))

# 6. Menyimpan Model dan Metadata Kategori untuk app.py
artifact = {
    'model': model_pipeline,
    'threshold': float(threshold),
    'platforms': sorted(df['Platform'].unique().tolist()),
    'genres': sorted(df['Genre'].unique().tolist()),
    'publishers': sorted(df['Publisher'].unique().tolist()),
    'min_year': int(df['Year'].min()),
    'max_year': int(df['Year'].max()),
}

output_path = 'vgsales_model.pkl'
joblib.dump(artifact, output_path)
print(f'Artefak model berhasil disimpan ke: {output_path}')
