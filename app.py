import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Topik Kendala Ulasan Tokopedia 2025', page_icon='🛒', layout='wide')

THRESH_DEFAULT = 0.40


@st.cache_resource
def muat_model():
    from preprocessing import preprocess
    paket = joblib.load('model_nmf_topik.joblib')
    return paket, preprocess


@st.cache_data
def muat_data():
    df = pd.read_csv('hasil_topik_nmf.csv')
    df['review_date'] = pd.to_datetime(df['review_date'], errors='coerce')
    if 'rekomendasi' not in df.columns:
        df['rekomendasi'] = ''
    df['rekomendasi'] = df['rekomendasi'].fillna('')
    if 'topic_conf' not in df.columns:
        df['topic_conf'] = np.nan
    df['topic_kode'] = np.where(df['topic'] >= 0, 'T' + (df['topic'] + 1).astype(str), 'T-')
    tw = pd.read_csv('top_words_per_topik.csv')
    ev = pd.read_csv('evaluasi_k.csv')
    ringkas = {}
    if os.path.exists('ringkasan.json'):
        with open('ringkasan.json', encoding='utf-8') as f:
            ringkas = json.load(f)
    return df, tw, ev, ringkas


def barh(seri, judul, warna='steelblue'):
    seri = seri.sort_values()
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.45 * len(seri) + 1)))
    ax.barh([str(i) for i in seri.index], seri.values, color=warna)
    ax.set_title(judul)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


paket, preprocess = muat_model()
df, tw, ev, ringkas = muat_data()
thresh = ringkas.get('thresh_conf', THRESH_DEFAULT)
nama_topik = {int(t): paket['topic_labels'][t] for t in paket['topic_labels'] if t >= 0}
reko_map = df[df['topic'] >= 0].groupby('topic')['rekomendasi'].first().to_dict()

# ---------------------------------------------------------------- sidebar
st.sidebar.header('Filter')
kat_semua = sorted(df['product_category'].dropna().unique())
kat = st.sidebar.multiselect('Kategori produk', kat_semua, default=kat_semua)
rmin, rmax = int(df['rating'].min()), int(df['rating'].max())
rating = st.sidebar.slider('Rentang rating', rmin, rmax, (rmin, rmax))
sembunyi = st.sidebar.checkbox('Sembunyikan ulasan ambigu (keyakinan rendah)', value=False)
dff = df[df['product_category'].isin(kat) & df['rating'].between(*rating)]
if sembunyi and dff['topic_conf'].notna().any():
    dff = dff[dff['topic_conf'] >= thresh]
st.sidebar.caption(f'{len(dff):,} dari {len(df):,} ulasan ditampilkan')

st.title('Topik Kendala Produk pada Ulasan Tokopedia 2025')
st.caption('Topic modeling NMF pada ulasan berating rendah dan sentimen non-positif (CRISP-DM, text mining).')

tab1, tab2, tab3, tab4, tab5 = st.tabs(['Ringkasan', 'Eksplor Topik', 'Kategori & Waktu', 'Coba Prediksi', 'Evaluasi'])

# ---------------------------------------------------------------- tab 1
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Ulasan kendala dianalisis', f'{len(df):,}')
    c2.metric('Jumlah topik (k)', ringkas.get('k', int(df.loc[df['topic'] >= 0, 'topic'].nunique())))
    c3.metric('Coherence C_v', f"{ringkas['coherence_nmf']:.3f}" if 'coherence_nmf' in ringkas else '-')
    c4.metric('Topic diversity', f"{ringkas['diversity']:.2f}" if 'diversity' in ringkas else '-')

    if len(dff) == 0:
        st.warning('Tidak ada ulasan yang cocok dengan filter.')
    else:
        kiri, kanan = st.columns([1.2, 1])
        with kiri:
            barh(dff['topic_label'].value_counts(normalize=True).mul(100).round(1), 'Proporsi topik kendala (%)', 'coral')
        with kanan:
            if ringkas.get('funnel'):
                st.markdown('**Alur penyaringan data**')
                st.dataframe(pd.DataFrame(ringkas['funnel'], columns=['Tahap', 'Jumlah ulasan']), hide_index=True)
            if df['topic_conf'].notna().any():
                persen = (df['topic_conf'] < thresh).mean() * 100
                st.info(f'{persen:.1f}% ulasan berkeyakinan rendah (campuran beberapa topik). Gunakan filter di sidebar untuk menyembunyikannya.')

# ---------------------------------------------------------------- tab 2
with tab2:
    daftar = sorted(nama_topik.items())
    pilih = st.selectbox('Pilih topik', [lbl for _, lbl in daftar])
    t = [k for k, lbl in daftar if lbl == pilih][0]
    st.subheader(pilih)
    kiri, kanan = st.columns([1, 1.2])
    with kiri:
        comp = paket['nmf'].components_[t]
        fn = np.array(paket['feature_names'])
        idx = comp.argsort()[-10:]
        barh(pd.Series(comp[idx], index=fn[idx]), 'Kata teratas topik (bobot NMF)')
    with kanan:
        sub = dff[dff['topic'] == t]
        st.metric('Jumlah ulasan (sesuai filter)', len(sub))
        if reko_map.get(t):
            st.markdown('**Rekomendasi tindakan**')
            st.write(reko_map[t])
        st.markdown('**Contoh ulasan paling representatif**')
        contoh = sub.nlargest(5, 'topic_weight')[['review_text', 'rating', 'product_category']]
        contoh.columns = ['Ulasan', 'Rating', 'Kategori']
        st.dataframe(contoh, hide_index=True)

# ---------------------------------------------------------------- tab 3
with tab3:
    if len(dff) == 0:
        st.warning('Tidak ada ulasan yang cocok dengan filter.')
    else:
        with st.expander('Keterangan kode topik'):
            for k, lbl in sorted(nama_topik.items()):
                st.write(lbl)
        st.markdown('**Topik per kategori produk (% per baris)**')
        ct = pd.crosstab(dff['product_category'], dff['topic_kode'], normalize='index').mul(100).round(1)
        st.dataframe(ct.style.background_gradient(cmap='YlGnBu', axis=None).format('{:.1f}'))
        st.caption('Kategori dengan ulasan sedikit kurang stabil persentasenya: ' + ', '.join(f'{k} (n={v})' for k, v in dff['product_category'].value_counts().items()))

        st.markdown('**Topik per rating (% per baris)**')
        ct2 = pd.crosstab(dff['rating'], dff['topic_kode'], normalize='index').mul(100).round(1)
        st.dataframe(ct2.style.background_gradient(cmap='YlOrRd', axis=None).format('{:.1f}'))

        st.markdown('**Tren per bulan**')
        d2 = dff.dropna(subset=['review_date']).copy()
        d2['bulan'] = d2['review_date'].dt.to_period('M').astype(str)
        tren = pd.crosstab(d2['bulan'], d2['topic_kode'])
        fig, ax = plt.subplots(figsize=(10, 4))
        tren.plot(kind='bar', stacked=True, colormap='tab20', ax=ax, width=.85)
        ax.set_xlabel('Bulan'); ax.set_ylabel('Jumlah ulasan')
        ax.legend(title='Topik', bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption('Jumlah ulasan per bulan kecil, jadi pola ini hanya indikasi.')

# ---------------------------------------------------------------- tab 4
with tab4:
    st.write('Tulis ulasan baru, model akan memprediksi topik kendalanya (pipeline yang sama: pembersihan, slang, negasi, stemming, TF-IDF, NMF).')
    teks = st.text_area('Ulasan', height=120, placeholder='contoh: Telurnya banyak yang pecah waktu sampai, packing nya kurang aman')
    if st.button('Prediksi topik'):
        if not teks.strip():
            st.warning('Isi dulu teks ulasannya.')
        else:
            tokens = preprocess(teks)
            vec = paket['tfidf'].transform([' '.join(tokens)])
            if vec.sum() == 0:
                st.warning('Tidak ada kata yang dikenali model dari teks ini. Coba tulis keluhan lebih rinci.')
            else:
                w = paket['nmf'].transform(vec).ravel()
                share = w / w.sum() if w.sum() > 0 else w
                urut = share.argsort()[::-1][:3]
                st.success(f'Topik terdekat: {paket["topic_labels"][int(urut[0])]}')
                st.metric('Keyakinan', f'{share[urut[0]]:.0%}')
                if share[urut[0]] < thresh:
                    st.info('Keyakinan rendah: ulasan ini kemungkinan campuran beberapa topik.')
                tabel = pd.DataFrame({'Topik': [paket['topic_labels'][int(i)] for i in urut],
                                      'Porsi bobot': [f'{share[i]:.0%}' for i in urut]})
                st.dataframe(tabel, hide_index=True)
                if reko_map.get(int(urut[0])):
                    st.markdown('**Rekomendasi tindakan**')
                    st.write(reko_map[int(urut[0])])
                st.caption('Token hasil preprocessing: ' + ', '.join(tokens))

# ---------------------------------------------------------------- tab 5
with tab5:
    st.markdown('**Pemilihan jumlah topik (k)**')
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
    for a, col, ttl in zip(ax, ['coherence', 'diversity', 'max_share'], ['Coherence C_v', 'Topic diversity', 'Proporsi topik terbesar']):
        a.plot(ev['k'], ev[col], marker='o')
        a.axvline(ringkas.get('k', paket.get('k')), color='gray', linestyle='--', alpha=.6)
        a.set_title(ttl); a.set_xlabel('k')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(ev.round(4), hide_index=True)

    st.markdown('**Ringkasan evaluasi model final**')
    baris = []
    if 'coherence_nmf' in ringkas:
        baris.append(('Coherence C_v NMF vs LDA', f"{ringkas['coherence_nmf']:.4f} vs {ringkas['coherence_lda']:.4f}"))
    if 'jaccard_seed' in ringkas:
        baris.append(('Rata-rata Jaccard antar seed', f"{ringkas['jaccard_seed']:.2f}"))
    if 'galat_latih' in ringkas:
        baris.append(('Galat rekonstruksi relatif latih / uji', f"{ringkas['galat_latih']:.4f} / {ringkas['galat_uji']:.4f}"))
    if 'persen_ambigu' in ringkas:
        baris.append(('Ulasan berkeyakinan rendah', f"{ringkas['persen_ambigu']:.1f}%"))
    if ringkas.get('akurasi_manual') is not None:
        lo, hi = ringkas['ci_manual']
        baris.append(('Akurasi penugasan topik (penilaian manual)', f"{ringkas['akurasi_manual']:.1%} (CI 95%: {lo:.1%} - {hi:.1%})"))
    if baris:
        st.dataframe(pd.DataFrame(baris, columns=['Metrik', 'Nilai']), hide_index=True)
    st.caption(f'Keterbatasan: data hanya {len(df):,} ulasan, topik dihasilkan secara unsupervised sehingga label bersifat interpretasi peneliti, dan filter kendala memakai rating serta label sentimen bawaan dataset.')
