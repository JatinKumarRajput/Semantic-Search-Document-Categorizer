# -----------------------------
# Optimized Document Categorizer & Semantic Search
# -----------------------------
import streamlit as st
import pickle
import pandas as pd
import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import accuracy_score
import tensorflow_hub as hub

# -----------------------------
# Load Models
# -----------------------------
with open("models/tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)

with open("models/ml_classifier.pkl", "rb") as f:
    classifier = pickle.load(f)

df = pd.read_csv("newsgroups_dataset.csv")
df = df.dropna(subset=['content'])

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in ENGLISH_STOP_WORDS])
    return text

df['clean_text'] = df['content'].apply(preprocess)

# -----------------------------
# Category Mapping
# -----------------------------
category_map = {
    "alt.atheism": "Atheism & Religion",
    "comp.graphics": "Computer Graphics",
    "comp.os.ms-windows.misc": "Windows OS",
    "comp.sys.ibm.pc.hardware": "IBM PC Hardware",
    "comp.sys.mac.hardware": "Mac Hardware",
    "comp.windows.x": "Windows X",
    "misc.forsale": "For Sale / Ads",
    "rec.autos": "Automobiles",
    "rec.motorcycles": "Motorcycles",
    "rec.sport.baseball": "Baseball",
    "rec.sport.hockey": "Hockey",
    "sci.crypt": "Cryptography",
    "sci.electronics": "Electronics",
    "sci.med": "Medical Science",
    "sci.space": "Space & Astronomy",
    "soc.religion.christian": "Christianity",
    "talk.politics.guns": "Politics: Guns",
    "talk.politics.mideast": "Politics: Middle East",
    "talk.politics.misc": "Politics: Misc",
    "talk.religion.misc": "Religion Misc",
}

# -----------------------------
# Calculate TF-IDF Classifier Accuracy
# -----------------------------
X = tfidf_vectorizer.transform(df['clean_text'])
y_true = df['category']
y_pred = classifier.predict(X)
accuracy = accuracy_score(y_true, y_pred)

# -----------------------------
# Semantic Search using Universal Sentence Encoder (TensorFlow Hub)
# -----------------------------
@st.cache_resource
def load_use_model():
    return hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")

use_model = load_use_model()

@st.cache_data
def embed_documents(docs):
    return use_model(docs).numpy()

# Compute embeddings once
doc_embeddings = embed_documents(df['clean_text'].tolist())

def semantic_search(query, df, top_k=5):
    query_clean = preprocess(query)
    query_vec = use_model([query_clean]).numpy()
    
    cos_scores = cosine_similarity(query_vec, doc_embeddings)[0]
    top_indices = np.argsort(cos_scores)[::-1][:top_k]
    
    results = df.iloc[top_indices].copy()
    results['similarity'] = cos_scores[top_indices]
    results['category'] = results['category'].map(lambda x: category_map.get(x, x))
    
    return results[['title', 'category', 'similarity']]

# -----------------------------
# Streamlit Interface
# -----------------------------
st.set_page_config(page_title="Document Categorizer & Semantic Search", layout="wide")
st.title("📄 Document Categorizer & Semantic Search")
st.write("Enter a query below to find the document category and top similar documents.")

# Sidebar with Model Info
st.sidebar.subheader("Model Info")
st.sidebar.write(f"✅ TF-IDF Classifier Accuracy: {accuracy*100:.2f}%")
st.sidebar.write(f"📄 Number of Documents: {df.shape[0]}")
st.sidebar.write(f"🗂️ Number of Categories: {len(df['category'].unique())}")
st.sidebar.write("⚙️ Model: TF-IDF + Logistic Regression")
st.sidebar.write("🔹 Semantic Search: Universal Sentence Encoder (USE)")

# User Query
query = st.text_input("Enter your query:")

if query:
    # Predict category
    query_clean = preprocess(query)
    query_vec = tfidf_vectorizer.transform([query_clean])
    pred_category = classifier.predict(query_vec)[0]
    human_category = category_map.get(pred_category, pred_category)
    st.success(f"**Predicted Category:** {human_category}")
    
    # Semantic search
    top_docs = semantic_search(query, df, top_k=5)
    st.subheader("Top 5 Similar Documents")
    st.table(top_docs)
