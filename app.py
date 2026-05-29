import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util
import ollama
import time
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Local Medical RAG", page_icon="🏥", layout="wide")
st.title("🏥 Privacy-Preserving Medical Knowledge Retrieval")
st.markdown("**Powered by ClinicalBERT & Ollama (Phi-3)** - *100% Offline & Secure*")

# ==========================================
# RESOURCE CACHING (Loads heavy models only once)
# ==========================================
@st.cache_data
def load_and_preprocess_data(filepath='pubmed_abstracts.csv', limit=None):
    """Loads and cleans the PubMed dataset."""
    raw_df = pd.read_csv(filepath)
    if limit:
        raw_df = raw_df.head(limit)
        
    melted_df = raw_df.melt(id_vars=[raw_df.columns[0]], var_name='topic', value_name='abstract')
    melted_df = melted_df.dropna(subset=['abstract'])
    melted_df['abstract'] = melted_df['abstract'].astype(str).str.replace(r"^\(\['|'\]\)$", "", regex=True)
    melted_df['doc_id'] = range(1, len(melted_df) + 1)
    
    return melted_df[['doc_id', 'topic', 'abstract']].copy()

@st.cache_resource
def load_tfidf_model(df):
    """Builds the TF-IDF Baseline model."""
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df['abstract'])
    return vectorizer, tfidf_matrix

@st.cache_resource
def load_bert_model(df):
    """Loads ClinicalBERT and builds dense embeddings."""
    model = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')
    embeddings = model.encode(df['abstract'].tolist(), convert_to_tensor=True)
    return model, embeddings

# ==========================================
# RETRIEVAL FUNCTIONS
# ==========================================
def retrieve_tfidf(query, matrix, vectorizer, df, k=3):
    query_vec = vectorizer.transform([query])
    sim_scores = cosine_similarity(query_vec, matrix).flatten()
    top_indices = np.argsort(sim_scores)[::-1][:k]
    return df.iloc[top_indices]['doc_id'].tolist()

def retrieve_bert(query, model, doc_embeddings, df, k=3):
    query_embedding = model.encode(query, convert_to_tensor=True)
    cos_scores = util.cos_sim(query_embedding, doc_embeddings)[0]
    top_indices = np.argsort(cos_scores.cpu().numpy())[::-1][:k]
    return df.iloc[top_indices]['doc_id'].tolist()

# ==========================================
# INITIALIZATION
# ==========================================
with st.spinner("Initializing Local RAG Pipeline... (This takes a moment on first boot to load models)"):
    # NOTE: Set limit=10000 for faster local testing, or remove limit entirely to load all 89k rows.
    df = load_and_preprocess_data(limit=10000) 
    tfidf_vectorizer, tfidf_matrix = load_tfidf_model(df)
    bert_model, bert_embeddings = load_bert_model(df)

st.success(f"✅ Pipeline Ready! Securely indexed {len(df):,} medical documents.")
st.divider()

# ==========================================
# UI: SEARCH & GENERATE
# ==========================================
# Sidebar for Settings
st.sidebar.header("⚙️ RAG Settings")
retrieval_method = st.sidebar.radio("Retrieval Engine", ("ClinicalBERT (Semantic)", "TF-IDF (Baseline)"))
top_k = st.sidebar.slider("Documents to Retrieve (Top-K)", min_value=1, max_value=5, value=3)

# Main Interface
user_query = st.text_input("Enter your clinical query:", placeholder="e.g., What are the effects of imaging modalities on patient outcomes?")

if st.button("Search & Generate Securely", type="primary"):
    if user_query:
        # --- 1. RETRIEVAL PHASE ---
        with st.spinner(f"Retrieving Top {top_k} documents using {retrieval_method}..."):
            start_time = time.time()
            
            if retrieval_method == "ClinicalBERT (Semantic)":
                top_doc_ids = retrieve_bert(user_query, bert_model, bert_embeddings, df, k=top_k)
            else:
                top_doc_ids = retrieve_tfidf(user_query, tfidf_matrix, tfidf_vectorizer, df, k=top_k)
                
            retrieved_texts = df[df['doc_id'].isin(top_doc_ids)]['abstract'].tolist()
            retrieval_time = time.time() - start_time

        # Display Retrieved Documents
        with st.expander(f"📄 View Retrieved Medical Context (Took {retrieval_time:.2f}s)", expanded=False):
            for i, text in enumerate(retrieved_texts):
                st.info(f"**Document {i+1} (ID: {top_doc_ids[i]}):**\n\n{text}")

        # --- 2. GENERATION PHASE (OLLAMA) ---
        with st.spinner("Generating grounded answer via local Phi-3..."):
            context_string = "\n\n".join([f"Document {i+1}: {text}" for i, text in enumerate(retrieved_texts)])
            
            # Strict Anti-Hallucination Prompt
            final_prompt = f"""
            SYSTEM RULES:
            1. You are a strict, secure clinical AI assistant.
            2. Answer the user's QUESTION using ONLY the medical information provided in the CONTEXT below.
            3. If the answer is not explicitly contained in the CONTEXT, you MUST reply exactly with: "I cannot answer this based on the retrieved documents."
            4. Do not use outside knowledge.

            CONTEXT:
            {context_string}

            QUESTION: {user_query}
            
            ANSWER:
            """
            
            try:
                # Query local Ollama server (Temperature 0 for factual consistency)
                response = ollama.chat(model='phi3', messages=[
                    {'role': 'user', 'content': final_prompt}
                ], options={'temperature': 0.0})
                
                st.subheader("🤖 Secure AI Summary")
                st.write(response['message']['content'])
                
            except Exception as e:
                st.error("❌ Error connecting to Ollama. Please ensure the Ollama app is open and running on your Mac.")
                st.write(f"Details: {e}")
    else:
        st.warning("Please enter a query to search.")

# ==========================================
# EVALUATION METRICS SECTION
# ==========================================
st.divider()
st.subheader("📊 System Architecture Metrics")
col1, col2, col3 = st.columns(3)
col1.metric(label="Documents Loaded", value=f"{len(df):,}")
col2.metric(label="TF-IDF Vocabulary Size", value=f"{len(tfidf_vectorizer.get_feature_names_out()):,}")
col3.metric(label="ClinicalBERT Dimensions", value="768")