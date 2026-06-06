
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import faiss
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt
import os

# Config
st.set_page_config(
    page_title="PeduliLindungi Topic Explorer",
    layout="wide"
)

RESULT_CSV   = "output/clustering_result.csv"
FAISS_INDEX  = "output/faiss_tweets.index"
MODEL_NAME   = "paraphrase-multilingual-MiniLM-L12-v2"

# Load data
@st.cache_data
def load_data():
    return pd.read_csv(RESULT_CSV)

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

@st.cache_resource
def load_index():
    if os.path.exists(FAISS_INDEX):
        return faiss.read_index(FAISS_INDEX)
    return None

df       = load_data()
df_clean = df[df["main_topic"] != "Noise / Outlier"]

# Sidebar
st.sidebar.title("Filter")
all_topics = sorted(df_clean["main_topic"].dropna().unique())
selected   = st.sidebar.multiselect("Pilih Topik", all_topics, default=all_topics)
df_sel     = df_clean[df_clean["main_topic"].isin(selected)]

# Header
st.title("Topic Discovery - PeduliLindungi Reviews")
st.caption("NoLimit Indonesia - Data Scientist Hiring Test")

col1, col2, col3 = st.columns(3)
col1.metric("Total Reviews",   f"{len(df):,}")
col2.metric("Topik Ditemukan", df_clean["main_topic"].nunique())
col3.metric("Noise / Outlier", f"{(df['main_topic'] == 'Noise / Outlier').sum():,}")

st.divider()

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["Scatter Plot", "Distribusi Topik", "Word Cloud", "Similarity Search"])

with tab1:
    st.subheader("Visualisasi Kluster (UMAP 2D)")
    fig = px.scatter(
        df_sel, x="x", y="y", color="main_topic",
        hover_data={"content": True, "x": False, "y": False},
        opacity=0.6, height=550
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.35))
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Jumlah Review per Topik")
    counts = df_sel["main_topic"].value_counts().sort_values()
    fig2   = px.bar(counts, orientation="h",
                    labels={"value": "Jumlah Review", "index": "Topik"}, height=400)
    fig2.update_layout(showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)

    fig_pie = px.pie(
        values=counts.values,
        names=counts.index,
        title="Proporsi Topik Review",
        hole=0.4
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

    st.dataframe(
        df_sel[["content", "main_topic"]].rename(
            columns={"content": "Review", "main_topic": "Topik"}
        ),
        use_container_width=True, height=300
    )

with tab3:
    st.subheader("Word Cloud per Topik")
    topic_wc = st.selectbox("Pilih topik:", all_topics)
    docs_wc  = df[df["main_topic"] == topic_wc]["text_clean"]
    wc_sw    = ["yang","dan","untuk","dengan","ini","itu","ada","saya",
                "kami","kita","mereka","di","ke","dari","pada","dalam",
                "agar","karena","juga","nya","sangat","membantu","bagus",
                "baik","berguna","bermanfaat","mudah","aplikasi",
                "pedulilindungi","peduli","lindungi"]
    vec  = TfidfVectorizer(max_features=100, stop_words=wc_sw, ngram_range=(1, 2))
    X    = vec.fit_transform(docs_wc)
    freq = dict(zip(vec.get_feature_names_out(), X.sum(axis=0).A1))
    wc   = WordCloud(width=900, height=400, background_color="white")
    wc.generate_from_frequencies(freq)
    fig3, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    st.pyplot(fig3)

with tab4:
    st.subheader("Similarity Search")
    st.caption("Cari review yang paling mirip dengan query kamu")
    query = st.text_input("Masukkan query:", placeholder="contoh: sertifikat tidak muncul")
    top_k = st.slider("Jumlah hasil:", 1, 10, 5)
    if query:
        model_obj = load_model()
        idx_obj   = load_index()
        if idx_obj is None:
            st.error("FAISS index tidak ditemukan. Jalankan notebook terlebih dahulu.")
        else:
            q_emb  = model_obj.encode([query], convert_to_numpy=True)
            q_norm = q_emb / np.linalg.norm(q_emb)
            dists, idxs = idx_obj.search(q_norm.astype("float32"), k=top_k)
            results = []
            for rank, (i, score) in enumerate(zip(idxs[0], dists[0]), 1):
                results.append({
                    "Rank"  : rank,
                    "Score" : round(float(score), 4),
                    "Review": df.iloc[i]["content"],
                    "Topik" : df.iloc[i]["main_topic"]
                })
            st.dataframe(pd.DataFrame(results), use_container_width=True)
