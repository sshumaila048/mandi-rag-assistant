import io
import json
import os
import re
from datetime import date, datetime

import numpy as np
import pandas as pd
import requests
import streamlit as st
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Prices are collected from the data.gov.in API by an India-side script and stored in the repo.
# price_history.csv keeps every collected day. The app reads it (falls back to latest_prices.csv).
REPO_RAW = "https://raw.githubusercontent.com/sshumaila048/mandi-rag-assistant/main/"
FILES = ["price_history.csv", "latest_prices.csv"]
KEYS = ["state", "district", "market", "commodity", "variety", "grade", "_date"]
ITEM_KEYS = ["market", "commodity", "variety", "grade"]

MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
          "september": 9, "october": 10, "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3,
          "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sept": 9, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
MON = "|".join(sorted(MONTHS, key=len, reverse=True))
HIST_RE = re.compile(r"\b(history|historical|trend|trends|yesterday|previous|earlier|past|before|since|over time|"
                     r"last week|last month|each day|every day|daily|so far|changed|change)\b")


# ---------------------------------------------------------------- data loading (no Streamlit needed)
def parse_history(text):
    if not text or not text.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    if "arrival_date" not in df.columns:
        return pd.DataFrame()
    prices = [c for c in ["min_price", "max_price", "modal_price"] if c in df.columns]
    for c in prices:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    try:
        df["_date"] = pd.to_datetime(df["arrival_date"], dayfirst=True, errors="coerce", format="mixed")
    except (TypeError, ValueError):
        df["_date"] = pd.to_datetime(df["arrival_date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=prices + ["_date"])
    df = df.drop_duplicates(subset=[k for k in KEYS if k in df.columns], keep="last")
    return df.reset_index(drop=True)


def row_to_text(row):
    return (
        f"On {row['_date']:%d %B %Y}, in {row.get('market', 'this')} market, "
        f"{row.get('district', '')}, {row.get('state', 'Maharashtra')}, the price of {row.get('commodity', 'this commodity')} "
        f"({row.get('variety', 'Other')}, {row.get('grade', 'Local')} grade) was: "
        f"Minimum ₹{row.get('min_price', 'N/A')}, Maximum ₹{row.get('max_price', 'N/A')}, "
        f"Modal (most common) price ₹{row.get('modal_price', 'N/A')} per quintal."
    )


def static_chunk_date(text):
    m = re.match(r"On (\d{1,2} [A-Za-z]+ \d{4})", text)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%d %B %Y").date()
    except ValueError:
        return None


def build_index(df, policy_chunks, static_chunks):
    chunks, sources, dords, is_price, is_new = [], [], [], [], []
    has_history = not df.empty
    if has_history:
        keys = [k for k in ITEM_KEYS if k in df.columns]
        newest = (df["_date"] == df.groupby(keys)["_date"].transform("max")) if keys else df["_date"] == df["_date"].max()
        for (_, row), flag in zip(df.iterrows(), newest):
            chunks.append(row_to_text(row)); sources.append("mandi_prices_history")
            dords.append(row["_date"].date().toordinal()); is_price.append(True); is_new.append(bool(flag))
    for c in static_chunks:
        d = static_chunk_date(c)
        if d is not None:
            chunks.append(c); sources.append("mandi_prices_static_archive")
            dords.append(d.toordinal()); is_price.append(True); is_new.append(not has_history)
    for c in policy_chunks:
        chunks.append(c); sources.append("pmkisan_pdf"); dords.append(0); is_price.append(False); is_new.append(False)
    vec = TfidfVectorizer(stop_words="english", max_features=8000)
    matrix = vec.fit_transform(chunks)
    price_ords = [o for o, p in zip(dords, is_price) if p]
    return {
        "chunks": chunks, "sources": sources, "vec": vec, "matrix": matrix,
        "dord": np.array(dords), "is_price": np.array(is_price), "is_new": np.array(is_new),
        "available": sorted(set(price_ords)), "latest": max(price_ords) if price_ords else None,
        "filtering": has_history, "n_history": len(df),
        "updated": str(df["fetched_at"].max()) if has_history and "fetched_at" in df.columns else "unknown",
    }


# ---------------------------------------------------------------- question understanding
def _safe_date(y, m, d):
    try:
        return date(y, m, d)
    except ValueError:
        return None


def extract_question_date(q, default_year):
    t = q.lower()
    m = re.search(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b", t)
    if m:
        return _safe_date(int(m[3]), int(m[2]), int(m[1]))
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t)
    if m:
        return _safe_date(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s*(?:of\s+)?({MON})\b(?:,?\s*(\d{{4}}))?", t)
    if m:
        return _safe_date(int(m[3]) if m[3] else default_year, MONTHS[m[2]], int(m[1]))
    m = re.search(rf"\b({MON})\b\s*(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(\d{{4}}))?", t)
    if m:
        return _safe_date(int(m[3]) if m[3] else default_year, MONTHS[m[1]], int(m[2]))
    return None


def choose_scope(q, idx):
    if not idx["filtering"]:
        return "all", None
    default_year = date.fromordinal(idx["latest"]).year if idx["latest"] else date.today().year
    d = extract_question_date(q, default_year)
    if d:
        return "date", d
    if HIST_RE.search(q.lower()):
        return "history", None
    return "latest", None


def retrieve(q, idx, top_k=5):
    scope, d = choose_scope(q, idx)
    if scope == "date" and d.toordinal() not in idx["available"]:
        return None, None, ("nodata", d)
    sims = cosine_similarity(idx["vec"].transform([q]), idx["matrix"]).flatten()
    if scope == "latest":
        sims = np.where(idx["is_price"] & ~idx["is_new"], -1.0, sims)
    elif scope == "date":
        sims = np.where(idx["is_price"] & (idx["dord"] != d.toordinal()), -1.0, sims)
    k = 8 if scope == "history" else top_k
    top = [i for i in sims.argsort()[-k:][::-1] if sims[i] > -1.0]
    return [idx["chunks"][i] for i in top], [idx["sources"][i] for i in top], (scope, d)


def ask(q, idx, client):
    try:
        chunks, sources, info = retrieve(q, idx)
        if chunks is None:
            first, last = date.fromordinal(idx["available"][0]), date.fromordinal(idx["available"][-1])
            return (f"I don't have prices stored for {info[1]:%d %b %Y}. Stored dates run from "
                    f"{first:%d %b %Y} to {last:%d %b %Y} ({len(idx['available'])} different days)."), [], []
        prompt = (
            "Answer the question using ONLY the information below. Each record states its own date, so mention "
            "the date in your answer. If the information doesn't contain the answer, say so clearly.\n\n"
            "Information:\n" + "\n".join(chunks) + f"\n\nQuestion: {q}\n\nAnswer:"
        )
        resp = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content, chunks, sources
    except Exception as e:
        return f"⚠️ Something went wrong: {e}", [], []


# ---------------------------------------------------------------- Streamlit app
@st.cache_data(ttl=600, show_spinner="Loading price history...")
def load_history_text():
    for name in FILES:
        try:
            r = requests.get(REPO_RAW + name, timeout=20)
            r.raise_for_status()
            return r.text, f"GitHub file {name}"
        except Exception:
            pass
    for name in FILES:
        if os.path.exists(name):
            with open(name, encoding="utf-8") as f:
                return f.read(), f"repo file {name}"
    return "", "missing"


@st.cache_resource
def load_static_chunks():
    with open("embeddings/all_chunks.json", "r") as f:
        chunks = json.load(f)
    with open("embeddings/chunk_sources.json", "r") as f:
        sources = json.load(f)
    return ([c for c, s in zip(chunks, sources) if s == "pmkisan_pdf"],
            [c for c, s in zip(chunks, sources) if s == "mandi_prices_csv"])


@st.cache_resource(ttl=600)
def get_index():
    text, origin = load_history_text()
    policy, static = load_static_chunks()
    idx = build_index(parse_history(text), policy, static)
    idx["origin"] = origin
    return idx


def show_sources(sources, types):
    with st.expander("📄 View source data used"):
        for i, s in enumerate(sources):
            st.write(f"**Source {i + 1}** ({types[i]}):")
            st.write(s)
            st.divider()


def main():
    st.set_page_config(page_title="Mandi Price & Farmer Scheme Assistant", page_icon="🌾", layout="wide")
    idx = get_index()
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
    with st.sidebar:
        st.title("🌾 About")
        st.write("Answers questions about **Maharashtra mandi prices** (AGMARKNET / data.gov.in) and the **PM-KISAN scheme**.")
        if idx["filtering"]:
            first, last = date.fromordinal(idx["available"][0]), date.fromordinal(idx["available"][-1])
            st.success(f"🟢 Price history: {idx['n_history']} records\n\nDates stored: {len(idx['available'])} "
                       f"({first:%d %b %Y} to {last:%d %b %Y})\n\nLast updated: {idx['updated']}")
            st.caption("By default the app answers with the newest price it has. Ask with a date (for example "
                       "\"price of onion on 21 Nov 2026\") or words like \"history\" or \"trend\" for older days.")
        else:
            st.warning("🟡 Price file not available. Using the saved snapshot of old Mumbai prices.")
        st.caption("Prices are collected from the data.gov.in API by an India-side script, because data.gov.in "
                   "does not accept requests from cloud servers outside India.")
        if st.button("🔄 Reload data now"):
            st.cache_data.clear(); st.cache_resource.clear(); st.rerun()
        if st.button("🗑️ Clear conversation"):
            st.session_state.messages = []; st.rerun()

    st.title("🌾 Mandi Price & Farmer Scheme Assistant")
    st.caption("Ask about vegetable/grain prices in Maharashtra mandis or the PM-KISAN scheme")
    if "messages" not in st.session_state:
        st.session_state.messages = []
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
                ans, srcs, types = ask(q, idx, client)
                st.write(ans)
                if srcs:
                    show_sources(srcs, types)
        st.session_state.messages.append({"role": "assistant", "content": ans, "sources": srcs, "source_types": types})
    if not st.session_state.messages:
        st.write("**Try asking:**")
        c1, c2, c3 = st.columns(3)
        c1.info("What is the price of onion today?")
        c2.info("Price of tomato on 21 Nov 2026")
        c3.info("What is PM-KISAN scheme?")


if __name__ == "__main__":
    main()
