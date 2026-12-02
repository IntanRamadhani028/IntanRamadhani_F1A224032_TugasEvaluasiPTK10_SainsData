# ==========================================
# 1. PERSIAPAN
# ==========================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    silhouette_score,
    mean_absolute_percentage_error
)
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram

# ==========================================
# 2. LOAD DATA
# ==========================================
path = "https://raw.githubusercontent.com/google/yggdrasil-decision-forests/main/yggdrasil_decision_forests/test_data/dataset/abalone.csv"

df_modelling = pd.read_csv(path)

print("=== DATA ABALONE ===")
print(df_modelling.head())
print("Ukuran Data:", df_modelling.shape)

# ==========================================
# 3. PEMERIKSAAN DAN PREPROCESSING DATA
# ==========================================
print("=== DESKRIPSI DATA ===")
print(df_modelling.describe())

print("=== TIPE DATA ===")
print(df_modelling.dtypes)

print("=== MISSING VALUE SEBELUM CLEANING ===")
print(df_modelling.isna().sum())

# Mengatasi Missing Value Kategorik
df_modelling["Type"] = df_modelling["Type"].fillna(
    df_modelling["Type"].mode()[0]
)

# Mengatasi Missing Value Numerik
kolom_numerik = df_modelling.select_dtypes(
    include=np.number
).columns

for col in kolom_numerik:
    df_modelling[col] = df_modelling[col].fillna(
        df_modelling[col].median()
    )

print("=== MISSING VALUE SETELAH CLEANING ===")
print(df_modelling.isna().sum())

# ==========================================
# 4. ENCODING DATA
# ==========================================
unique_type = df_modelling["Type"].unique()

print("Kategori Type:", unique_type)

# Encoding Nominal
df_modelling["encoding_type"] = LabelEncoder().fit_transform(
    df_modelling["Type"]
)

# Encoding Ordinal
df_modelling[["ordinal_encoding"]] = OrdinalEncoder(
    categories=[["I", "F", "M"]]
).fit_transform(
    df_modelling[["Type"]]
)

# Pengecekan Encoding
pengecekan_encoding = df_modelling.groupby("Type")[
    ["encoding_type", "ordinal_encoding"]
].first()

print("=== PENGECEKAN ENCODING ===")
print(pengecekan_encoding)

# Encoding Dummies
df_encoded = pd.get_dummies(
    df_modelling,
    columns=["Type"],
    drop_first=True,
    dtype=int
)

print("=== DATA SETELAH ENCODING ===")
print(df_encoded.head())


# ==========================================
# 5. KASUS 1: REGRESI LINEAR
# MEMPREDIKSI JUMLAH CINCIN ABALONE
# ==========================================
# Menentukan Variabel X dan Y
X = df_encoded[
    [
        "LongestShell",
        "Diameter",
        "Height",
        "WholeWeight",
        "ShuckedWeight",
        "VisceraWeight",
        "ShellWeight",
        "Type_I",
        "Type_M"
    ]
]

y = df_encoded["Rings"]

# Membagi Data Training dan Testing
x_traine, x_test, y_traine, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    train_size=0.8,
    random_state=42
)

# ------------------------------------------
# STANDARISASI
# ------------------------------------------
scaler = StandardScaler()

norm_x_traine = scaler.fit_transform(x_traine)

norm_x_test = scaler.transform(x_test)

print("Mean:", scaler.mean_)
print("Scale:", scaler.scale_)
print("Variance:", scaler.var_)

# ------------------------------------------
# MEMBUAT MODEL REGRESI
# ------------------------------------------
# Training Model
regresi = LinearRegression()

model_regresi = regresi.fit(
    norm_x_traine,
    y_traine
)

coef_regresi = model_regresi.coef_

intercept_regresi = model_regresi.intercept_

print("Koefisien Regresi:", coef_regresi)
print("Intercept:", intercept_regresi)

# ------------------------------------------
# MENCARI Y DUGA
# ------------------------------------------
y_predict_traine = model_regresi.predict(
    norm_x_traine
)

y_predict_test = model_regresi.predict(
    norm_x_test
)

# ------------------------------------------
# MENGUJI MODEL
# ------------------------------------------
r2_traine = r2_score(
    y_traine,
    y_predict_traine
)

r2_test = r2_score(
    y_test,
    y_predict_test
)

MSE_metric = mean_squared_error(
    y_test,
    y_predict_test
)

RMSE_test = np.sqrt(MSE_metric)

MAPE_metric = mean_absolute_percentage_error(
    y_test,
    y_predict_test
)

print("\n=== AKURASI MODEL REGRESI ===")
print(f"R2 Traine: {r2_traine:.2f}")
print(f"R2 Test: {r2_test:.2f}")
print(f"Nilai MSE: {MSE_metric:.2f}")
print(f"Nilai RMSE: {RMSE_test:.2f}")
print(f"Nilai MAPE: {MAPE_metric:.2f}")

# ==========================================
# 6. KASUS 2: HIERARCHICAL CLUSTERING
# SEGMENTASI TIPE ABALONE
# ==========================================
# Menentukan Fitur Clustering
list_fitur_HC = df_encoded[
    [
        "LongestShell",
        "Diameter",
        "Height",
        "WholeWeight",
        "ShuckedWeight",
        "VisceraWeight",
        "ShellWeight",
        "Rings",
        "Type_I",
        "Type_M"
    ]
]

# ------------------------------------------
# MEMBAGI DATA TRAINING DAN TESTING
# ------------------------------------------
traine_data_hc, test_data_hc = train_test_split(
    list_fitur_HC,
    test_size=0.15,
    train_size=0.85,
    random_state=42
)

print("\nJumlah Data Training:", len(traine_data_hc))
print("Jumlah Data Testing:", len(test_data_hc))

# ------------------------------------------
# STANDARISASI
# ------------------------------------------
scaler_hc = StandardScaler()

scale_traine_hc = scaler_hc.fit_transform(
    traine_data_hc
)

scale_test_hc = scaler_hc.transform(
    test_data_hc
)

print("Mean:", scaler_hc.mean_)
print("Scale:", scaler_hc.scale_)
print("Variance:", scaler_hc.var_)

# ------------------------------------------
# MENENTUKAN LINKAGE DAN DENDROGRAM
# ------------------------------------------
"""
Linkage merupakan metode untuk menentukan
jarak antarcluster dalam proses penggabungan
cluster. Metode yang digunakan yaitu Ward.
"""

linkage_hc = linkage(
    scale_traine_hc,
    method="ward"
)


"""
Dendrogram merupakan diagram berbentuk pohon
yang menunjukkan proses penggabungan objek
menjadi beberapa cluster.
"""

fig, axes = plt.subplots(
    2, 2,
    figsize=(14, 8)
)

dendrogram(
    linkage_hc,
    truncate_mode="lastp",
    ax=axes[0, 0]
)

axes[0, 0].set_title("Lastp (Default p=30)")


dendrogram(
    linkage_hc,
    truncate_mode="lastp",
    p=7,
    ax=axes[0, 1]
)

axes[0, 1].set_title("Lastp, p=7")


dendrogram(
    linkage_hc,
    truncate_mode="level",
    ax=axes[1, 0]
)

axes[1, 0].set_title("Level (Default p=30)")


dendrogram(
    linkage_hc,
    truncate_mode="level",
    p=3,
    ax=axes[1, 1]
)

axes[1, 1].set_title("Level, p=3")

plt.tight_layout()

plt.show()

# ------------------------------------------
# MEMBUAT MODEL
# ------------------------------------------
k_optimal1 = 2

k_optimal2 = 3


# Hierarchical Clustering k=2
agglomerative_model1 = AgglomerativeClustering(
    n_clusters=k_optimal1,
    linkage="ward"
).fit_predict(scale_traine_hc)

# Hierarchical Clustering k=3
agglomerative_model2 = AgglomerativeClustering(
    n_clusters=k_optimal2,
    linkage="ward"
).fit_predict(scale_traine_hc)

# ------------------------------------------
# EVALUASI MODEL
# ------------------------------------------
sil_hc1 = silhouette_score(
    scale_traine_hc,
    agglomerative_model1
)

sil_hc2 = silhouette_score(
    scale_traine_hc,
    agglomerative_model2
)

print("\n=== EVALUASI MODEL HIERARCHICAL ===")
print(f"Silhouette Hierarchical k=2: {sil_hc1:.2f}")
print(f"Silhouette Hierarchical k=3: {sil_hc2:.2f}")

# ------------------------------------------
# INTERPRETASI MODEL
# ------------------------------------------
hasil_clustering_hc = traine_data_hc.copy()

hasil_clustering_hc["clustering_hc_model1"] = (
    agglomerative_model1
)

hasil_clustering_hc["clustering_hc_model2"] = (
    agglomerative_model2
)

# Interpretasi Cluster k=2
inter_cluster_hc1 = (
    hasil_clustering_hc
    .groupby("clustering_hc_model1")[
        [
            "LongestShell",
            "Diameter",
            "Height",
            "WholeWeight",
            "ShuckedWeight",
            "VisceraWeight",
            "ShellWeight",
            "Rings"
        ]
    ]
    .mean()
    .round(2)
)

inter_cluster_hc1["jumlah"] = (
    hasil_clustering_hc["clustering_hc_model1"]
    .value_counts()
    .sort_index()
)

print("\n=== INTERPRETASI HIERARCHICAL k=2 ===")
print(inter_cluster_hc1)

# Interpretasi Cluster k=3
inter_cluster_hc2 = (
    hasil_clustering_hc
    .groupby("clustering_hc_model2")[
        [
            "LongestShell",
            "Diameter",
            "Height",
            "WholeWeight",
            "ShuckedWeight",
            "VisceraWeight",
            "ShellWeight",
            "Rings"
        ]
    ]
    .mean()
    .round(2)
)

inter_cluster_hc2["jumlah"] = (
    hasil_clustering_hc["clustering_hc_model2"]
    .value_counts()
    .sort_index()
)

print("\n=== INTERPRETASI HIERARCHICAL k=3 ===")

print(inter_cluster_hc2)

# ------------------------------------------
# PIVOT TABLE HASIL CLUSTERING
# ------------------------------------------
hasil_clustering_hc["Type"] = df_modelling.loc[
    hasil_clustering_hc.index,
    "Type"
]

print("\n=== PIVOT TABLE HIERARCHICAL k=2 ===")

print(
    pd.crosstab(
        hasil_clustering_hc["clustering_hc_model1"],
        hasil_clustering_hc["Type"]
    )
)

print("-" * 60)

print("\n=== PIVOT TABLE HIERARCHICAL k=3 ===")

print(
    pd.crosstab(
        hasil_clustering_hc["clustering_hc_model2"],
        hasil_clustering_hc["Type"]
    )
)

# ==========================================
# 7. KESIMPULAN HASIL MODEL
# ==========================================
print("\n==========================================")
print("KESIMPULAN HASIL MODELLING")
print("==========================================")
print("R2 Testing Regresi:", round(r2_test, 2))
print("RMSE Regresi:", round(RMSE_test, 2))
print("MAPE Regresi:", round(MAPE_metric, 2))
print("Silhouette HC k=2:", round(sil_hc1, 2))
print("Silhouette HC k=3:", round(sil_hc2, 2))

if sil_hc1 > sil_hc2:
    print("Cluster terbaik berdasarkan Silhouette: k=2")
else:
    print("Cluster terbaik berdasarkan Silhouette: k=3")