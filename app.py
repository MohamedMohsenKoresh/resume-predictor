import gradio as gr
import pandas as pd
import joblib
import re
from scipy.sparse import hstack, csr_matrix
import os
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    pass 

VECTORIZER_OUT = "tfidf_vectorizer.joblib"
MODEL_OUT = "hybrid_model.joblib"
EMBEDDER_DIR = "embedder" 

# Vectorizers 
try:
    vecs = joblib.load(VECTORIZER_OUT)
    word_vec = vecs["word"]
    char_vec = vecs["char"]
    clf = joblib.load(MODEL_OUT)
except Exception as e:
    print(f" : Wrong dutring loading{e}")
    print( "Be sure files are exist")
    exit()

# Embedder BERT
use_bert = False
try:
    if 'SentenceTransformer' in locals() and os.path.exists(EMBEDDER_DIR):
        embedder = SentenceTransformer(EMBEDDER_DIR)
        use_bert = True
        print(" Embedder loaded successfully.")
    else:
        print(" Embedder folder not found or library not available; running TF-IDF only.")
except Exception as e:
    print(f" An error occurred while loading the embedder: {e}")
    print("Running TF-IDF only.")


# Preprocessing
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|@\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9أ-ي ]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Feature Engineering
def make_features(texts):
    texts_clean = [clean_text(t) for t in texts]
    x_w = word_vec.transform(texts_clean)
    x_c = char_vec.transform(texts_clean)

    if use_bert:
        emb = embedder.encode(texts_clean, show_progress_bar=False)
        emb_sparse = csr_matrix(emb)
        X = hstack([x_w, x_c, emb_sparse]).tocsr()
    else:
        X = hstack([x_w, x_c]).tocsr()

    return X

# Gradio
def predict(file):
    if file is None:
        return None

    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine="openpyxl")
    except Exception as e:
        return f"  :Wrong in reading {e}"

    if "Resume" not in df.columns:
        return "Resume column shoud be exist  "

    texts = df["Resume"].astype(str).tolist()
    X = make_features(texts)

    preds = clf.predict(X)
    df["Predicted Category"] = preds

    out_path = "predicted.xlsx"
    df.to_excel(out_path, index=False)

    return out_path

demo = gr.Interface(
    fn=predict,
   
    inputs=gr.File(), 
    outputs=gr.File(),
   
    title="Resume Screening - MMK",
    description="" 
)

if __name__ == "__main__":
    demo.launch()