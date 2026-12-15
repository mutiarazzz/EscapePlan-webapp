"""
EscapePlan — Membuat ulang artefak model clustering untuk web app.

Mereplikasi preprocessing & pelatihan model final dari notebook Tahap 3
(K-Means, k = 8, fitur S1: Log_Price + Jarak_Pusat_Kota_km + one-hot Category),
dilatih pada seluruh 437 destinasi dengan RANDOM_STATE = 42.

Jalankan:  python train_model.py
Output  :  artifacts/escapeplan_model_clustering.joblib
           artifacts/escapeplan_hasil_clustering.csv   (sama seperti notebook)
           artifacts/destinasi_app.csv                 (+ Lat, Long, Description untuk web app)
"""
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

RANDOM_STATE = 42
BEST_K = 8
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
ART_DIR = ROOT / "artifacts"


def locate_dataset() -> Path:
    local = DATA_DIR / "tourism_with_id.csv"
    if local.exists():
        return local
    import kagglehub

    base = Path(kagglehub.dataset_download("aprabowo/indonesia-tourism-destination"))
    DATA_DIR.mkdir(exist_ok=True)
    for f in base.rglob("*.csv"):
        shutil.copy(f, DATA_DIR / f.name)
    return local


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def clean(df_raw: pd.DataFrame) -> pd.DataFrame:
    cols_drop = ["Unnamed: 11", "Unnamed: 12", "Coordinate", "Time_Minutes"]
    df = df_raw.drop(columns=[c for c in cols_drop if c in df_raw.columns]).copy()
    for col in ["Place_Name", "Description", "Category", "City"]:
        df[col] = df[col].astype(str).str.strip()
    df = df.drop_duplicates(subset="Place_Id").reset_index(drop=True)

    centers = df.groupby("City")[["Lat", "Long"]].transform("median")
    df["Jarak_raw_km"] = haversine_km(df["Lat"], df["Long"], centers["Lat"], centers["Long"])
    df["Koordinat_Anomali"] = df["Jarak_raw_km"] > 100
    jarak_valid = df["Jarak_raw_km"].mask(df["Koordinat_Anomali"])
    df["Jarak_Pusat_Kota_km"] = jarak_valid.fillna(jarak_valid.groupby(df["City"]).transform("median"))
    df["Log_Price"] = np.log1p(df["Price"])
    return df


def main():
    df = clean(pd.read_csv(locate_dataset()))
    cats = sorted(df["Category"].unique())

    sc_price = StandardScaler().fit(df[["Log_Price"]])
    sc_dist = RobustScaler().fit(df[["Jarak_Pusat_Kota_km"]])
    X = np.hstack([
        sc_price.transform(df[["Log_Price"]]),
        sc_dist.transform(df[["Jarak_Pusat_Kota_km"]]),
        pd.get_dummies(df["Category"]).reindex(columns=cats, fill_value=0).values.astype(float),
    ])

    km = KMeans(n_clusters=BEST_K, n_init=10, random_state=RANDOM_STATE).fit(X)
    df["Cluster"] = km.labels_

    print(f"Data: {len(df)} destinasi | Fitur: {X.shape[1]} | k = {BEST_K}")
    print(f"Silhouette={silhouette_score(X, km.labels_):.3f}  "
          f"DBI={davies_bouldin_score(X, km.labels_):.3f}  "
          f"CH={calinski_harabasz_score(X, km.labels_):.1f}")
    print("Ukuran klaster:", df["Cluster"].value_counts().sort_index().to_dict())

    ART_DIR.mkdir(exist_ok=True)
    out_cols = ["Place_Id", "Place_Name", "Category", "City", "Price", "Rating", "Jarak_Pusat_Kota_km", "Cluster"]
    df[out_cols].to_csv(ART_DIR / "escapeplan_hasil_clustering.csv", index=False)
    df[out_cols + ["Lat", "Long", "Description"]].to_csv(ART_DIR / "destinasi_app.csv", index=False)
    joblib.dump(
        {
            "estimator": km,
            "assigner": None,
            "sc_price": sc_price,
            "sc_dist": sc_dist,
            "categories": cats,
            "model_name": "K-Means",
            "k": BEST_K,
        },
        ART_DIR / "escapeplan_model_clustering.joblib",
    )
    print(f"Artefak tersimpan di {ART_DIR}/")


if __name__ == "__main__":
    main()
