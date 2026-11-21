import io
import json

import pandas as pd
import requests
import streamlit as st
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Mandi Price & Farmer Scheme Assistant", page_icon="🌾", layout="wide")

# Latest prices are collected from the data.gov.in API by an India-side script (fetch_prices.py)
# and stored in this repo. The cloud app reads that file, so it never calls data.gov.in directly
# (data.gov.in refuses or stalls requests from cloud servers outside India).
DATA_URL = "https://raw.githubusercontent.com/sshumaila048/mandi-rag-assistant/main/latest_prices.csv"


@st.cache_data(ttl=600, show_spinner="Loading latest mandi prices...")
def load_latest_prices():
    try:
        r = requests.get(DATA_URL, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip().lower() for c in df.columns]
        return df, None
    except Exception as e:
        return pd.DataFrame(), type(e).__name__


def clean(df):
    if df.empty:
        return df
    df = df.drop_duplicates()
    cols = [c for c in ["min_price", "max_price", "modal_price"] if c in df.columns]
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna(subset=cols)


def row_to_text(row):
    return (
        f"On {row.get('arrival_date', 'an unspecified date')}, in {row.get('market', 'this')} market, "
        f"{row.get('district', '')}, {row.get('state', 'Maharashtra')}, the price of {row.get('commodity', 'this commodity')} "
        f"({row.get('variety', 'Other')}, {row.get('grade', 'Local')} grade) was: "
        f"Minimum ₹{row.get('min_price', 'N/A')}, Maximum ₹{row.get('max_price', 'N/A')}, "
        f"Modal (most common) price ₹{row.get('modal_price', 'N/A')} per quintal."
    )


@st.cache_resource
def load_static_chunks():
    with open("embeddings/all_chunks.json", "r") as f:
        chunks = json.load(f)
    with open("embeddings/chunk_sources.json", "r") as f:
        sources = json.load(f)
    policy = [c for c, s in zip(chunks, sources) if s == "pmkisan_pdf"]
    static_prices = [c for c, s in zip(chunks, sources) if s == "mandi_prices_csv"]
    return policy, static_prices


@st.cache_resource(ttl=600)
def build_index():
    policy, static_prices = load_static_chunks()
    df, err = load_latest_prices()
    df = clean(df)
    if not df.empty:
        price_chunks = df.apply(row_to_text, axis=1).tolist()
        price_src = ["mandi_prices_latest_file"] * len(price_chunks)
        mode, updated = "latest", str(df["fetched_at"].max()) if "fetched_at" in df.columns else "unknown"
    else:
        price_chunks = static_prices
        price_src = ["mandi_prices_static_fallback"] * len(price_chunks)
        mode, updated = "fallback", err or "empty file"
    chunks = price_chunks + policy
    sources = price_src + ["pmkisan_pdf"] * len(policy)
    vec = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vec.fit_transform(chunks)
    return chunks, sources, vec, matrix, len(price_chunks), mode, updated


all_chunks, chunk_sources, vectorizer, tfidf_matrix, price_count, mode, updated = build_index()
client_groq = Groq(api_key=st.secrets["GROQ_API_KEY"])


def retrieve(question, top_k=5):
    sims = cosine_similarity(vectorizer.transform([question]), tfidf_matrix).flatten()
    idx = sims.argsort()[-top_k:][::-1]
    return [all_chunks[i] for i in idx], [chunk_sources[i] for i in idx]


def ask(question):
    try:
        chunks, sources = retrieve(question)
        prompt = (
            "Answer the question using ONLY the information below. If the information doesn't contain "
            "the answer, say so clearly.\n\nInformation:\n" + "\n".join(chunks) + f"\n\nQuestion: {question}\n\nAnswer:"
        )
        resp = client_groq.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content, chunks, sources
    except Exception as e:
        return f"⚠️ Something went wrong: {e}", [], []


with st.sidebar:
    st.title("🌾 About")
    st.write("Answers questions about **Maharashtra mandi prices** (AGMARKNET / data.gov.in) and the **PM-KISAN scheme**.")
    if mode == "latest":
        st.success(f"🟢 Latest collected data: {price_count} price records\n\nLast updated: {updated}")
    else:
        st.warning(f"🟡 Latest file not available ({updated}). Using saved snapshot: {price_count} records")
    st.caption("Prices are fetched from the data.gov.in API by an India-side collector script and stored in the repository, because data.gov.in does not accept requests from cloud servers outside India.")
    if st.button("🔄 Reload data now"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

st.title("🌾 Mandi Price & Farmer Scheme Assistant")
st.caption("Ask about vegetable/grain prices in Maharashtra mandis or the PM-KISAN scheme")

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources, types):
    with st.expander("📄 View source data used"):
        for i, s in enumerate(sources):
            st.write(f"**Source {i + 1}** ({types[i]}):")
            st.write(s)
            st.divider()


for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m["role"] == "assistant" and m.get("sources"):
            show_sources(m["sources"], m["source_types"])

q = st.chat_input("Ask about a commodity price or PM-KISAN scheme...")
if q:
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Searching data and generating answer..."):
            ans, srcs, types = ask(q)
            st.write(ans)
            if srcs:
                show_sources(srcs, types)
    st.session_state.messages.append({"role": "assistant", "content": ans, "sources": srcs, "source_types": types})

if not st.session_state.messages:
    st.write("**Try asking:**")
    c1, c2, c3 = st.columns(3)
    c1.info("What is the price of onion today?")
    c2.info("Compare tomato and potato prices")
    c3.info("What is PM-KISAN scheme?")
