"""EscapePlan — Web app rekomendasi destinasi wisata (Streamlit).

Jalankan lokal:  streamlit run app.py
"""
import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

from recommender import CLUSTER_INFO, JARAK_OPSI, RENTANG_HARGA, Recommender

st.set_page_config(page_title="EscapePlan", page_icon="🧭", layout="wide")

# ------------------------------------------------------------------ tema
GREEN, TERRA, SAND, INK, MUTED, LINE = "#2F5D50", "#B5562F", "#F6F1E7", "#2E2A24", "#6B6355", "#E2D8C6"
CLUSTER_COLORS = ["#9C907B", "#6F8F5A", "#2F5D50", "#C98A5A", "#5E8299", "#B5562F", "#8A6D3B", "#9A86A6"]

st.markdown(f"""
<style>
.block-container {{padding-top: 3.5rem; max-width: 1180px;}}
h1, h2, h3 {{font-weight: 500 !important; letter-spacing: -0.01em;}}
.ep-head {{display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; margin-bottom:.25rem;}}
.ep-brand {{font-family: "Source Serif 4", "Source Serif Pro", Georgia, serif; font-size: 2.1rem; color:{INK}; line-height:1.1;}}
.ep-tag {{color:{MUTED}; font-size: 1rem;}}
.ep-card {{background:#fff; border:1px solid {LINE}; border-radius:10px; padding:14px 16px;}}
.ep-cluster {{background:#F3E3D8; border-left:4px solid {TERRA}; padding:12px 16px; margin:.5rem 0 1rem; border-radius:0;}}
.ep-cluster b {{font-family: "Source Serif 4", Georgia, serif; font-weight:500; font-size:1.15rem; color:#6E2F17;}}
.ep-cluster span {{color:#8A3E20;}}
.ep-opt {{background:#fff; border:1px solid {LINE}; border-radius:10px; padding:12px 14px; height:100%;}}
.ep-opt.best {{border:2px solid {GREEN};}}
.ep-opt .t {{font-size:.8rem; color:{MUTED};}}
.ep-opt .v {{font-size:1.35rem; font-weight:500; color:{INK};}}
.ep-opt .s {{font-size:.85rem; color:{MUTED};}}
.ep-note {{color:#8A3E20; font-size:.85rem;}}
.ep-dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}}
.ep-small {{color:{MUTED}; font-size:.85rem;}}
div[data-testid="stMetric"] {{background:#fff; border:1px solid {LINE}; border-radius:10px; padding:10px 14px;}}
div[data-testid="stMetricLabel"] p {{color:{MUTED};}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_recommender():
    return Recommender()


rec = load_recommender()
df = rec.df
CLUSTER_LABEL = {c: f"{c} · {CLUSTER_INFO[c][0]}" for c in range(rec.k)}


def rupiah(x: float) -> str:
    return "Gratis" if x == 0 else f"Rp{x:,.0f}".replace(",", ".")


def rb(x: float) -> str:
    return "Rp0" if x == 0 else (f"Rp{x/1000:,.0f}rb".replace(",", ".") if x >= 1000 else rupiah(x))


def seg_chart(data: pd.DataFrame, mode: str, user=None, height=360):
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
    pts = alt.Chart(d).mark_circle(size=55, opacity=0.8).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("Place_Name", title="Destinasi"), "City", "Category", "Tiket", "Segmen"],
    )
    layers = [pts]
    if user is not None:
        u = pd.DataFrame([user])
        ux = "PC1" if mode == "PCA 2D" else "Jarak_Pusat_Kota_km"
        uy = "PC2" if mode == "PCA 2D" else "Price"
        base = alt.Chart(u).encode(x=f"{ux}:Q", y=f"{uy}:Q")
        layers += [
            base.mark_point(shape="diamond", size=320, filled=True, color=TERRA, stroke=INK, strokeWidth=1),
            base.mark_text(text="Preferensimu", dx=14, dy=-12, align="left", color="#8A3E20", fontWeight=500),
        ]
    return alt.layer(*layers).properties(height=height).configure_view(stroke=LINE).configure_axis(
        gridColor="#EFE7D8", labelColor=MUTED, titleColor=MUTED, domainColor=LINE)


def map_layer(data: pd.DataFrame, cluster=None, zoom=None):
    d = data.copy()
    d["Tiket"] = d["Price"].map(rupiah)
    d["color"] = [[181, 86, 47, 220] if (cluster is None or c == cluster) else [156, 144, 123, 200] for c in d["Cluster"]]
    if zoom is None:
        zoom = 9 if d["City"].nunique() == 1 else 5.5
    view = pdk.ViewState(latitude=d["Lat"].mean(), longitude=d["Long"].mean(), zoom=zoom)
    layer = pdk.Layer("ScatterplotLayer", d, get_position="[Long, Lat]", get_fill_color="color",
                      get_radius=600, radius_min_pixels=6, radius_max_pixels=14, pickable=True,
                      stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1)
    return pdk.Deck(layers=[layer], initial_view_state=view, map_provider="carto", map_style="light",
                    tooltip={"html": "<b>{Place_Name}</b><br/>{Category} · {Tiket} · ★ {Rating}",
                             "style": {"backgroundColor": INK, "color": SAND, "fontSize": "12px"}})


# ------------------------------------------------------------------ header
st.markdown(
    '<div class="ep-head"><span class="ep-brand">EscapePlan</span>'
    '<span class="ep-tag">Temukan destinasi yang pas dengan gaya dan budget liburanmu.</span></div>',
    unsafe_allow_html=True,
)

tab_rec, tab_sim, tab_seg, tab_about = st.tabs(["Rekomendasi", "Destinasi serupa", "Segmen klaster", "Tentang model"])

# ================================================================== REKOMENDASI
with tab_rec:
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        city = c1.selectbox("Kota", ["Semua kota"] + sorted(df["City"].unique()))
        category = c2.selectbox("Kategori wisata", rec.categories, index=rec.categories.index("Cagar Alam"))
        jarak_label = c3.selectbox("Lokasi", list(JARAK_OPSI), index=2)
        rentang = st.pills("Harga tiket per orang (bisa pilih lebih dari satu)", list(RENTANG_HARGA),
                           selection_mode="multi", default=["Gratis", "< Rp10rb", "Rp10–25rb"])
        city_f = None if city == "Semua kota" else city
        st.markdown(f'<span class="ep-small">{rec.count_in_range(rentang, city_f)} destinasi dalam rentang ini'
                    f'{"" if rentang else " (semua harga)"}</span>', unsafe_allow_html=True)
        c4, c5, c6 = st.columns([2, 2, 1.2], vertical_alignment="bottom")
        min_rating = c4.slider("Rating minimal", 3.0, 5.0, 4.0, 0.1, format="%.1f ★")
        top_n = c5.slider("Jumlah hasil", 3, 20, 10)
        cari = c6.button("Cari rekomendasi", type="primary", use_container_width=True)

    if cari:
        st.session_state["res"] = rec.recommend(category, rentang, jarak_label, city=city_f,
                                                min_rating=min_rating, top_n=top_n)
        st.session_state["res_id"] = st.session_state.get("res_id", 0) + 1

    res = st.session_state.get("res")
    if res is None:
        st.markdown('<p class="ep-small" style="margin-top:1rem">Atur preferensimu, lalu tekan '
                    '<b>Cari rekomendasi</b>.</p>', unsafe_allow_html=True)
    else:
        cl, hasil = res["cluster"], res["hasil"]
        label, desc = CLUSTER_INFO[cl]
        st.markdown(f'<div class="ep-cluster"><b>Klaster {cl} · {label}</b><br><span>{desc} '
                    f'Preferensimu paling dekat ke segmen ini.</span></div>', unsafe_allow_html=True)

        if hasil.empty:
            st.warning("Belum ada destinasi yang cocok. Coba tambah rentang harga, turunkan rating minimal, "
                       "atau pilih \"Semua kota\".")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Hasil", len(hasil))
            m2.metric("Rata-rata tiket", rb(hasil["Price"].mean()))
            m3.metric("Rata-rata rating", f"{hasil['Rating'].mean():.1f} ★")
            m4.metric("Destinasi gratis", int((hasil["Price"] == 0).sum()))
            if res["n_fallback"]:
                st.info(f"{res['n_fallback']} destinasi diambil dari klaster terdekat karena pilihan di klaster ini terbatas.")

            left, right = st.columns([1.6, 1])
            with left:
                tabel = pd.DataFrame({
                    "Pilih": [i < 3 for i in range(len(hasil))],
                    "Destinasi": hasil["Place_Name"],
                    "Kota": hasil["City"],
                    "Tiket": hasil["Price"].map(rupiah),
                    "Rating": hasil["Rating"],
                    "Jarak": hasil["Jarak_Pusat_Kota_km"].map(lambda v: f"±{v:.0f} km"),
                    "Alasan": hasil["Alasan"],
                })
                edited = st.data_editor(
                    tabel, hide_index=True, use_container_width=True, key=f"editor_{st.session_state['res_id']}",
                    disabled=[c for c in tabel.columns if c != "Pilih"],
                    column_config={
                        "Pilih": st.column_config.CheckboxColumn("Pilih", width="small",
                                                                 help="Centang untuk dimasukkan ke rencana trip"),
                        "Rating": st.column_config.NumberColumn(format="%.1f ★", width="small"),
                        "Jarak": st.column_config.TextColumn(width=70),
                        "Kota": st.column_config.TextColumn(width=90),
                        "Alasan": st.column_config.TextColumn(width="medium"),
                    },
                )
            with right:
                st.pydeck_chart(map_layer(hasil, cluster=cl), height=360)
                st.caption("Arahkan kursor ke titik untuk melihat nama destinasi.")

            with st.expander("Baca deskripsi destinasi"):
                for _, r in hasil.iterrows():
                    st.markdown(f"**{r['Place_Name']}** · {r['City']} · {rupiah(r['Price'])} · ★ {r['Rating']}")
                    st.caption(r["Description"])

            # ---------------------------------------------------- rencanakan trip
            st.markdown("### Rencanakan trip")
            b1, b2 = st.columns(2)
            budget = b1.number_input("Budget liburan untuk tiket (Rp)", min_value=0, value=200_000, step=10_000,
                                     format="%d")
            n_orang = b2.number_input("Jumlah orang", min_value=1, max_value=50, value=1, step=1)
            st.markdown(f'<span class="ep-small">Dengan budget {rupiah(budget)} untuk {n_orang} orang, '
                        f'kamu bisa pilih:</span>', unsafe_allow_html=True)

            opsi = rec.trip_options(hasil, budget, n_orang)
            cols = st.columns(3)
            for i, (col, o) in enumerate(zip(cols, opsi)):
                n = len(o["tempat"])
                with col:
                    if n == 0:
                        body = '<div class="v">—</div><div class="s">Budget belum cukup untuk 1 tempat</div>'
                    else:
                        body = (f'<div class="v">{rupiah(o["total"]) if o["total"] else "Gratis"}</div>'
                                f'<div class="s">{n} tempat · sisa {rupiah(o["sisa"]) if o["sisa"] else "Rp0"}</div>')
                    st.markdown(f'<div class="ep-opt{" best" if i == 1 else ""}"><div class="t">{o["nama"]}</div>'
                                f'{body}</div>', unsafe_allow_html=True)
                    if n:
                        with st.expander("Lihat tempat"):
                            for _, r in o["tempat"].iterrows():
                                st.markdown(f"- {r['Place_Name']} · {rupiah(r['Price'])}/orang")

            pilihan = hasil[edited["Pilih"].values]
            total = float((pilihan["Price"] * n_orang).sum())
            st.markdown(f"**Susun sendiri:** {len(pilihan)} tempat dicentang × {n_orang} orang = "
                        f"**{rupiah(total) if total else 'Rp0'}** dari {rupiah(budget) if budget else 'Rp0'}")
            st.progress(min(total / budget, 1.0) if budget else 0.0)
            if budget and total > budget:
                st.markdown(f'<span class="ep-note">Melebihi budget {rupiah(total - budget)}. '
                            f'Kurangi tempat atau pilih yang lebih murah.</span>', unsafe_allow_html=True)

            n1, n2 = st.columns([3, 1], vertical_alignment="center")
            n1.markdown('<span class="ep-note">ⓘ Estimasi hanya tiket masuk. Belum termasuk transportasi, makan, '
                        'penginapan, dan biaya lain-lain.</span>', unsafe_allow_html=True)
            rencana = pilihan.assign(Jumlah_Orang=n_orang, Subtotal=pilihan["Price"] * n_orang)[
                ["Place_Name", "City", "Category", "Price", "Jumlah_Orang", "Subtotal", "Rating"]]
            n2.download_button("Unduh rencana (CSV)", rencana.to_csv(index=False).encode("utf-8"),
                               file_name="rencana_trip_escapeplan.csv", mime="text/csv",
                               use_container_width=True, disabled=rencana.empty)

        # -------------------------------------------------------- posisi di segmen
        st.markdown("### Posisimu di segmen klaster")
        mode = st.segmented_control("Tampilan", ["Harga vs jarak", "PCA 2D"], default="Harga vs jarak",
                                    key="mode_rec", label_visibility="collapsed") or "Harga vs jarak"
        user_pt = {"Jarak_Pusat_Kota_km": res["user_jarak"], "Price": res["user_price"],
                   "PC1": res["user_pc"][0], "PC2": res["user_pc"][1]}
        st.altair_chart(seg_chart(df, mode, user=user_pt), use_container_width=True)
        st.caption("Setiap titik adalah satu destinasi, warnanya menunjukkan klaster. "
                   "Tanda belah ketupat adalah posisi preferensimu di ruang fitur model.")

# ================================================================== DESTINASI SERUPA
with tab_sim:
    st.markdown('<p class="ep-small">Pilih destinasi yang kamu suka. EscapePlan mencari destinasi lain di klaster '
                'yang sama dengan harga, jarak, dan kategori paling mirip.</p>', unsafe_allow_html=True)
    s1, s2 = st.columns([3, 1], vertical_alignment="bottom")
    opts = df.sort_values("Place_Name")
    name_of = dict(zip(df["Place_Id"], df["Place_Name"] + " (" + df["City"] + ")"))
    pid = s1.selectbox("Destinasi acuan", opts["Place_Id"], format_func=name_of.get)
    same_city = s2.checkbox("Hanya kota yang sama", value=True)
    ref, sim = rec.similar(pid, same_city=same_city, top_n=6)
    st.markdown(f'<div class="ep-cluster"><b>{ref["Place_Name"]}</b><br><span>{ref["Category"]} · {ref["City"]} · '
                f'{rupiah(ref["Price"])} · ★ {ref["Rating"]} · ±{ref["Jarak_Pusat_Kota_km"]:.0f} km dari pusat kota · '
                f'Klaster {ref["Cluster"]} ({CLUSTER_INFO[ref["Cluster"]][0]})</span></div>', unsafe_allow_html=True)
    if sim.empty:
        st.info("Belum ada destinasi serupa di kota ini. Coba hilangkan centang \"Hanya kota yang sama\".")
    else:
        cols = st.columns(3)
        for i, (_, r) in enumerate(sim.iterrows()):
            cols[i % 3].markdown(
                f'<div class="ep-card" style="margin-bottom:12px"><b>{r["Place_Name"]}</b><br>'
                f'<span class="ep-small">{r["City"]} · {r["Category"]}</span><br>'
                f'<span style="color:{TERRA};font-weight:500">{rupiah(r["Price"])}</span> · ★ {r["Rating"]} · '
                f'±{r["Jarak_Pusat_Kota_km"]:.0f} km</div>', unsafe_allow_html=True)

# ================================================================== SEGMEN KLASTER
with tab_seg:
    st.markdown(f'<p class="ep-small">{len(df)} destinasi dikelompokkan oleh {rec.model_name} menjadi {rec.k} segmen '
                'berdasarkan harga tiket, jarak ke pusat kota, dan kategori wisata.</p>', unsafe_allow_html=True)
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
    st.altair_chart(seg_chart(df, mode_s, height=420), use_container_width=True)
    pilih = st.selectbox("Lihat anggota klaster", range(rec.k), format_func=CLUSTER_LABEL.get)
    anggota = df[df["Cluster"] == pilih].sort_values("Rating", ascending=False)
    st.dataframe(pd.DataFrame({
        "Destinasi": anggota["Place_Name"], "Kota": anggota["City"], "Kategori": anggota["Category"],
        "Tiket": anggota["Price"].map(rupiah), "Rating": anggota["Rating"],
        "Jarak": anggota["Jarak_Pusat_Kota_km"].map(lambda v: f"±{v:.0f} km"),
    }), hide_index=True, use_container_width=True,
        column_config={"Rating": st.column_config.NumberColumn(format="%.1f ★")})

# ================================================================== TENTANG MODEL
with tab_about:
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
1. Preferensimu (kategori, rentang harga, lokasi) diubah ke ruang fitur yang sama dengan data latih.
   Untuk harga, dipakai batas atas rentang tertinggi yang kamu pilih.
2. Model memprediksi klaster yang paling sesuai.
3. Destinasi di klaster itu difilter (kota, rentang harga, rating), lalu diurutkan dengan skor
   **60% rating + 40% kemiripan fitur**. Jika hasilnya kurang, dilengkapi dari klaster terdekat.
4. Rencana trip menyusun paket dari daftar rekomendasi yang total tiketnya muat di budget liburanmu.

### Batasan
Data hanya memuat harga tiket masuk. Estimasi trip belum termasuk transportasi, makan, dan penginapan.
""")
