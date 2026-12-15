"""EscapePlan — Web app rekomendasi destinasi wisata (Streamlit).

Jalankan lokal:  streamlit run app.py

Halaman:
  /               web EscapePlan (web/index.html) dengan hasil model K-Means dari recommender.py
  /tentang-model  visualisasi segmen klaster dan penjelasan model
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from recommender import CLUSTER_INFO, Recommender

st.set_page_config(page_title="EscapePlan", page_icon="🧭", layout="wide", initial_sidebar_state="collapsed")

WEB_HTML = Path(__file__).parent / "web" / "index.html"

# ------------------------------------------------------------------ tema (tosca nusantara)
PRIMARY, INK, MUTED, LINE = "#08807F", "#023047", "#4F6272", "#DCE8EA"
CLUSTER_COLORS = ["#8E7DBE", "#14B8B0", "#08807F", "#FB8500", "#219EBC", "#E76F51", "#FFB703", "#5FA35A"]


@st.cache_resource
def load_recommender():
    return Recommender()


rec = load_recommender()
df = rec.df
CLUSTER_LABEL = {c: f"{c} · {CLUSTER_INFO[c][0]}" for c in range(rec.k)}


def rupiah(x: float) -> str:
    return "Gratis" if x == 0 else f"Rp{x:,.0f}".replace(",", ".")


@st.cache_data
def web_page() -> str:
    """index.html + data destinasi dan hasil model (dihitung sekali, lalu di-cache)."""
    payload = json.dumps(rec.web_payload(), ensure_ascii=False).replace("</", "<\\/")
    return WEB_HTML.read_text(encoding="utf-8").replace("__EP_PAYLOAD__", payload)


# ================================================================== HALAMAN UTAMA
def home():
    # Web EscapePlan mengisi seluruh layar; elemen bawaan Streamlit disembunyikan.
    st.markdown("""
<style>
header[data-testid="stHeader"], footer, #MainMenu, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] {display:none !important;}
.stMainBlockContainer, .block-container {padding:0 !important; max-width:100% !important;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {overflow:hidden !important;}
[data-testid="stVerticalBlock"] {gap:0 !important;}
iframe {display:block; width:100%; height:100vh !important; border:0;}
</style>""", unsafe_allow_html=True)
    components.html(web_page(), height=900, scrolling=True)


# ================================================================== TENTANG MODEL
def seg_chart(data: pd.DataFrame, mode: str, height=420):
    """Scatter segmen klaster. mode: 'Harga vs jarak' (fitur asli) atau 'PCA 2D' (ruang fitur model)."""
    d = data.assign(Segmen=data["Cluster"].map(CLUSTER_LABEL), Tiket=data["Price"].map(rupiah))
    if mode == "PCA 2D":
        x = alt.X("PC1:Q", title="Komponen utama 1")
        y = alt.Y("PC2:Q", title="Komponen utama 2")
    else:
        x = alt.X("Jarak_Pusat_Kota_km:Q", title="Jarak ke pusat kota (km)", scale=alt.Scale(type="symlog", constant=5))
        y = alt.Y("Price:Q", title="Harga tiket (Rp, skala log)", scale=alt.Scale(type="symlog", constant=2000))
    color = alt.Color("Segmen:N", scale=alt.Scale(domain=list(CLUSTER_LABEL.values()), range=CLUSTER_COLORS),
                      legend=alt.Legend(title="Klaster", orient="right"))
    pts = alt.Chart(d).mark_circle(size=55, opacity=0.85).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("Place_Name", title="Destinasi"), "City", "Category", "Tiket", "Segmen"],
    )
    return pts.properties(height=height).configure_view(stroke=LINE).configure_axis(
        gridColor="#E6F0F1", labelColor=MUTED, titleColor=MUTED, domainColor=LINE)


def model_page():
    st.markdown(f"""
<style>
.block-container {{padding-top: 2.5rem; max-width: 1180px;}}
h1, h2, h3 {{letter-spacing: -0.02em;}}
.ep-card {{background:#fff; border:1px solid {LINE}; border-radius:14px; padding:14px 16px;}}
.ep-dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}}
.ep-small {{color:{MUTED}; font-size:.85rem;}}
</style>""", unsafe_allow_html=True)
    st.page_link(home_page, label="← Kembali ke EscapePlan")
    st.title("Tentang model dan segmen data")
    st.markdown(f'<p class="ep-small">{len(df)} destinasi dikelompokkan oleh {rec.model_name} menjadi {rec.k} segmen '
                'berdasarkan harga tiket, jarak ke pusat kota, dan kategori wisata.</p>', unsafe_allow_html=True)

    st.subheader("Segmen klaster")
    prof = rec.cluster_profile()
    for row in range(2):
        cols = st.columns(4)
        for j, col in enumerate(cols):
            c = row * 4 + j
            p = prof.loc[c]
            col.markdown(
                f'<div class="ep-card" style="margin-bottom:12px;min-height:150px">'
                f'<span class="ep-dot" style="background:{CLUSTER_COLORS[c]}"></span>'
                f'<b>Klaster {c} · {CLUSTER_INFO[c][0]}</b><br>'
                f'<span class="ep-small">{CLUSTER_INFO[c][1]}</span><br>'
                f'<span class="ep-small">{p["Jumlah"]} destinasi · median {rupiah(p["Median_Harga"])} · '
                f'±{p["Median_Jarak_km"]:.0f} km · ★ {p["Rata2_Rating"]:.2f}</span></div>',
                unsafe_allow_html=True)
    mode_s = st.segmented_control("Tampilan grafik", ["Harga vs jarak", "PCA 2D"], default="Harga vs jarak",
                                  key="mode_seg") or "Harga vs jarak"
    st.altair_chart(seg_chart(df, mode_s), use_container_width=True)
    pilih = st.selectbox("Lihat anggota klaster", range(rec.k), format_func=CLUSTER_LABEL.get)
    anggota = df[df["Cluster"] == pilih].sort_values("Rating", ascending=False)
    st.dataframe(pd.DataFrame({
        "Destinasi": anggota["Place_Name"], "Kota": anggota["City"], "Kategori": anggota["Category"],
        "Tiket": anggota["Price"].map(rupiah), "Rating": anggota["Rating"],
        "Jarak": anggota["Jarak_Pusat_Kota_km"].map(lambda v: f"±{v:.0f} km"),
    }), hide_index=True, use_container_width=True,
        column_config={"Rating": st.column_config.NumberColumn(format="%.1f ★")})

    st.markdown(f"""
### Data
[Indonesia Tourism Destination (Kaggle)](https://www.kaggle.com/datasets/aprabowo/indonesia-tourism-destination):
437 destinasi di Jakarta, Yogyakarta, Bandung, Semarang, dan Surabaya.

### Fitur clustering (8 dimensi)
- **Harga tiket**: `log(1 + harga)`, distandardisasi (StandardScaler)
- **Jarak ke pusat kota**: jarak haversine ke median koordinat destinasi di kota tersebut (RobustScaler)
- **Kategori wisata**: one-hot, 6 kategori

### Model
**{rec.model_name}, k = {rec.k}**, dipilih dari perbandingan K-Means, Agglomerative (Ward), dan Gaussian Mixture
melalui 30× repeated hold-out. Hasil uji: Silhouette 0,527 · DBI 0,863 · stabilitas ARI 0,931.

### Cara kerja rekomendasi
1. Untuk setiap gaya liburan yang dipilih, preferensi (kategori, rentang harga, lokasi) diubah ke ruang fitur
   yang sama dengan data latih. Untuk harga, dipakai batas atas rentang tertinggi yang dipilih.
2. Model memprediksi klaster terdekat untuk setiap gaya liburan.
3. Destinasi difilter (kota, gaya liburan, rentang harga, rating). Anggota klaster hasil prediksi didahulukan,
   lalu diurutkan dengan skor **60% rating + 40% kemiripan fitur**. Hasil dari beberapa gaya diselang-seling.
4. Paket trip (seimbang, hemat, rating terbaik) disusun bergiliran dari setiap gaya liburan sampai budget
   tiket habis. User juga bisa menyusun sendiri.

### Batasan
Data hanya memuat harga tiket masuk. Estimasi trip belum termasuk transportasi, makan, dan penginapan.
""")


home_page = st.Page(home, title="EscapePlan", icon="🧭", default=True)
pg = st.navigation([home_page, st.Page(model_page, title="Tentang model", url_path="tentang-model")],
                   position="hidden")
pg.run()
