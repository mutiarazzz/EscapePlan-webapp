"""
Logika rekomendasi EscapePlan (terpisah dari UI agar bisa dipakai ulang di Streamlit / Flask / API).

Alur:
  input user (kategori, rentang harga tiket, preferensi jarak)
    -> transformasi fitur yang sama dengan saat training (StandardScaler, RobustScaler, one-hot)
    -> K-Means.predict() => klaster user
    -> ambil destinasi di klaster tsb, filter kota / rentang harga / rating
    -> urutkan dengan skor gabungan (kemiripan fitur + rating)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ART_DIR = Path(__file__).parent / "artifacts"

# Label hasil interpretasi profil klaster (median harga, % gratis, jarak, kategori dominan)
CLUSTER_INFO = {
    0: ("Religi & belanja gratis", "Tempat ibadah, pusat perbelanjaan, dan wisata kuliner tanpa tiket masuk di tengah kota."),
    1: ("Alam dekat kota", "Taman hutan, bukit, dan curug bertiket murah yang tidak jauh dari pusat kota."),
    2: ("Alam pinggiran", "Cagar alam di pinggiran kota (±32 km dari pusat) untuk suasana yang lebih alami."),
    3: ("Taman hiburan berbayar", "Taman rekreasi, kebun binatang, dan wahana dengan tiket masuk."),
    4: ("Wisata bahari", "Pantai dan wisata laut, umumnya jauh dari pusat kota (±42 km)."),
    5: ("Budaya & sejarah berbayar", "Museum, candi, keraton, dan situs sejarah dengan tiket masuk."),
    6: ("Budaya gratis pusat kota", "Monumen, bangunan bersejarah, dan kampung budaya gratis di pusat kota."),
    7: ("Taman kota gratis", "Taman kota dan ruang publik gratis untuk bersantai."),
}

# label -> (nilai jarak untuk model, batas bawah, batas atas) dalam km
JARAK_OPSI = {
    "Dekat pusat kota (< 5 km)": (3.0, 0, 5),
    "Sedang (5–15 km)": (10.0, 5, 15),
    "Jauh / pinggiran (> 15 km)": (35.0, 15, np.inf),
}

# label -> (harga min, harga max, harga yang dipakai model)
RENTANG_HARGA = {
    "Gratis": (0, 0, 0),
    "< Rp10rb": (1, 9_999, 9_999),
    "Rp10–25rb": (10_000, 25_000, 25_000),
    "Rp25–50rb": (25_001, 50_000, 50_000),
    "Rp50–100rb": (50_001, 100_000, 100_000),
    "> Rp100rb": (100_001, np.inf, 250_000),
}
HARGA_DEFAULT_MODEL = 50_000  # dipakai jika user tidak memilih rentang harga

# pilihan lokasi di halaman web -> jarak (km) yang dipakai model; "bebas" = median kategori
WEB_JARAK = {"dekat": 3.0, "sedang": 10.0, "jauh": 35.0}


class Recommender:
    def __init__(self, art_dir: Path = ART_DIR):
        # Aman: file .joblib ini dibuat sendiri oleh train_model.py, bukan dari sumber luar.
        bundle = joblib.load(art_dir / "escapeplan_model_clustering.joblib")
        self.model = bundle["estimator"]
        self.sc_price = bundle["sc_price"]
        self.sc_dist = bundle["sc_dist"]
        self.categories = bundle["categories"]
        self.k = bundle["k"]
        self.model_name = bundle["model_name"]

        self.df = pd.read_csv(art_dir / "destinasi_app.csv")
        self.X = self._features(self.df["Price"], self.df["Jarak_Pusat_Kota_km"], self.df["Category"])
        self.pca = PCA(n_components=2, random_state=42).fit(self.X)
        pcs = self.pca.transform(self.X)
        self.df["PC1"], self.df["PC2"] = pcs[:, 0], pcs[:, 1]

    # ---------- transformasi fitur (identik dengan notebook) ----------
    def _features(self, price, jarak, category) -> np.ndarray:
        log_price = np.log1p(np.asarray(price, dtype=float)).reshape(-1, 1)
        jarak = np.asarray(jarak, dtype=float).reshape(-1, 1)
        cat = pd.get_dummies(pd.Series(category)).reindex(columns=self.categories, fill_value=0).values.astype(float)
        return np.hstack([
            self.sc_price.transform(pd.DataFrame(log_price, columns=["Log_Price"])),
            self.sc_dist.transform(pd.DataFrame(jarak, columns=["Jarak_Pusat_Kota_km"])),
            cat,
        ])

    # ---------- util rentang harga ----------
    @staticmethod
    def price_mask(prices: pd.Series, rentang: list) -> pd.Series:
        if not rentang:
            return pd.Series(True, index=prices.index)
        mask = pd.Series(False, index=prices.index)
        for r in rentang:
            lo, hi, _ = RENTANG_HARGA[r]
            mask |= prices.between(lo, hi)
        return mask

    @staticmethod
    def model_price(rentang: list) -> float:
        if not rentang:
            return HARGA_DEFAULT_MODEL
        return max(RENTANG_HARGA[r][2] for r in rentang)

    def count_in_range(self, rentang, city=None, category=None) -> int:
        d = self.df if not city else self.df[self.df["City"] == city]
        if category:
            d = d[d["Category"] == category]
        return int(self.price_mask(d["Price"], rentang).sum())

    def user_vector(self, category, rentang, jarak_label):
        return self._features([self.model_price(rentang)], [JARAK_OPSI[jarak_label][0]], [category])

    # ---------- rekomendasi berdasarkan preferensi ----------
    def nearest_cluster(self, x_user, category) -> int:
        """K-Means: klaster terdekat di antara klaster yang memang berisi kategori ini
        (mis. "Pusat Perbelanjaan + Jauh" tidak dipaksa masuk segmen alam pinggiran)."""
        d_centroid = self.model.transform(x_user)[0]
        share = self.df.loc[self.df["Category"] == category, "Cluster"].value_counts(normalize=True)
        valid = sorted(share[share >= 0.10].index)  # abaikan klaster yang cuma berisi 1-2 tempat "nyasar"
        return int(min(valid, key=lambda c: d_centroid[c])) if valid else int(np.argmin(d_centroid))

    def web_payload(self) -> dict:
        """Data untuk halaman web: destinasi + vektor fitur, dan hasil model untuk setiap kombinasi
        pilihan user (kategori x harga x lokasi). Halaman web memakai hasil prediksi K-Means ini
        apa adanya; JavaScript hanya menghitung kemiripan dan menyusun paket."""
        d = self.df
        rows = [dict(id=int(r.Place_Id), n=r.Place_Name, c=r.Category, k=r.City, p=int(r.Price),
                     r=float(r.Rating), j=round(float(r.Jarak_Pusat_Kota_km), 1), cl=int(r.Cluster),
                     la=round(float(r.Lat), 5), lo=round(float(r.Long), 5), d=str(r.Description).strip(),
                     x=np.round(self.X[i], 4).tolist())
                for i, r in enumerate(d.itertuples())]
        price_values = sorted({v[2] for v in RENTANG_HARGA.values()} | {HARGA_DEFAULT_MODEL})
        combos = {}
        for cat in self.categories:
            dist_values = {**WEB_JARAK, "bebas": float(d.loc[d["Category"] == cat, "Jarak_Pusat_Kota_km"].median())}
            for pv in price_values:
                for dk, dv in dist_values.items():
                    x = self._features([pv], [dv], [cat])
                    combos[f"{cat}|{int(pv)}|{dk}"] = {"cl": self.nearest_cluster(x, cat),
                                                       "x": np.round(x[0], 4).tolist()}
        clusters = {int(k): {"label": v[0], "desc": v[1]} for k, v in CLUSTER_INFO.items()}
        return {"rows": rows, "clusters": clusters, "combos": combos}

    def recommend(self, category, rentang, jarak_label, city=None, min_rating=0.0, top_n=10):
        x_user = self.user_vector(category, rentang, jarak_label)
        cluster = self.nearest_cluster(x_user, category)
        _, j_lo, j_hi = JARAK_OPSI[jarak_label]

        df = self.df.copy()
        df["Jarak_Fitur"] = np.linalg.norm(self.X - x_user, axis=1)
        # kategori = pilihan eksplisit user -> filter wajib (bukan sekadar input klaster)
        mask = (self.price_mask(df["Price"], rentang) & (df["Rating"] >= min_rating)
                & (df["Category"] == category))
        if city:
            mask &= df["City"] == city
        cand = df[mask].copy()

        # skor: 60% rating + 40% kemiripan fitur (dinormalisasi 0..1)
        sim = 1 - cand["Jarak_Fitur"] / (cand["Jarak_Fitur"].max() or 1) if not cand.empty else 0.0
        cand["Skor"] = (0.6 * (cand["Rating"] - 3.0) / 2.0 + 0.4 * sim).round(3)

        result = cand[cand["Cluster"] == cluster].sort_values("Skor", ascending=False).head(top_n)
        n_fallback = 0
        if len(result) < top_n:  # lengkapi dari klaster lain (kategori & kota tetap sama)
            extra = cand[cand["Cluster"] != cluster].sort_values(["Jarak_Fitur", "Rating"], ascending=[True, False])
            extra = extra.head(top_n - len(result))
            n_fallback = len(extra)
            result = pd.concat([result, extra])
        result = result.reset_index(drop=True)
        result["Alasan"] = [self._reason(r, category, j_lo, j_hi, cluster) for _, r in result.iterrows()]
        pc = self.pca.transform(x_user)[0]
        return {"cluster": cluster, "hasil": result, "n_fallback": n_fallback, "user_pc": pc,
                "category": category, "city": city, "top_n": top_n,
                "user_price": self.model_price(rentang), "user_jarak": JARAK_OPSI[jarak_label][0]}

    @staticmethod
    def _reason(r, category, j_lo, j_hi, cluster):
        alasan = []
        if r["Category"] == category:
            alasan.append("kategori sesuai")
        alasan.append("gratis" if r["Price"] == 0 else "tiket dalam rentang")
        if j_lo <= r["Jarak_Pusat_Kota_km"] < j_hi:
            alasan.append("lokasi sesuai")
        if r["Rating"] >= 4.5:
            alasan.append("rating tinggi")
        if r["Cluster"] != cluster:
            alasan.append("dari klaster terdekat")
        return " · ".join(alasan).capitalize()

    # ---------- paket trip ----------
    @staticmethod
    def trip_options(hasil: pd.DataFrame, budget: float, n_orang: int):
        """Susun 3 opsi paket (greedy) dari daftar rekomendasi yang total tiketnya muat di budget."""
        def greedy(order, max_tempat):
            pilih, total = [], 0
            for _, r in order.iterrows():
                biaya = r["Price"] * n_orang
                if total + biaya <= budget and len(pilih) < max_tempat:
                    pilih.append(r)
                    total += biaya
            return pd.DataFrame(pilih), total

        specs = [
            ("Opsi hemat", "Paling banyak tempat dengan biaya terendah", hasil.sort_values(["Price", "Rating"], ascending=[True, False]), 5),
            ("Opsi seimbang", "Perpaduan skor rekomendasi dan harga", hasil.sort_values("Skor", ascending=False), 4),
            ("Opsi rating terbaik", "Tempat dengan rating tertinggi", hasil.sort_values(["Rating", "Price"], ascending=[False, True]), 3),
        ]
        out = []
        for nama, desc, order, mx in specs:
            places, total = greedy(order, mx)
            out.append({"nama": nama, "desc": desc, "tempat": places, "total": total, "sisa": budget - total})
        return out

    # ---------- destinasi serupa (item-to-item) ----------
    def similar(self, place_id: int, same_city=True, top_n=5):
        idx = self.df.index[self.df["Place_Id"] == place_id][0]
        ref = self.df.loc[idx]
        df = self.df.copy()
        df["Jarak_Fitur"] = np.linalg.norm(self.X - self.X[idx], axis=1)
        mask = (df["Cluster"] == ref["Cluster"]) & (df["Place_Id"] != place_id)
        if same_city:
            mask &= df["City"] == ref["City"]
        return ref, df[mask].sort_values(["Jarak_Fitur", "Rating"], ascending=[True, False]).head(top_n)

    def cluster_profile(self) -> pd.DataFrame:
        d = self.df
        prof = d.groupby("Cluster").agg(
            Jumlah=("Place_Id", "count"),
            Median_Harga=("Price", "median"),
            Persen_Gratis=("Price", lambda s: round((s == 0).mean() * 100)),
            Median_Jarak_km=("Jarak_Pusat_Kota_km", "median"),
            Rata2_Rating=("Rating", "mean"),
        )
        prof["Kategori_Dominan"] = d.groupby("Cluster")["Category"].agg(lambda s: s.value_counts().index[0])
        prof.insert(0, "Label", [CLUSTER_INFO[c][0] for c in prof.index])
        return prof.round(2)
