from fastapi import FastAPI, Query
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Learning Path Recommender")

# Load & Preprocess Data
df = pd.read_csv("coursea_data.csv")
# Membersihkan data dari nilai kosong jika ada
df['course_title'] = df['course_title'].fillna('')

# Inisialisasi Vectorizer
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['course_title'])

@app.get("/recommend")
def recommend_course(
    keyword: str = Query(..., description="Topik yang ingin dipelajari"),
    difficulty: str = Query(..., description="Beginner, Intermediate, Mixed, atau Advanced")
):
    # 1. Transformasi input user ke vektor
    query_vec = tfidf.transform([keyword])
    
    # 2. Hitung similarity
    cosine_sim = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    # 3. Masukkan skor ke dataframe sementara
    temp_df = df.copy()
    temp_df['similarity_score'] = cosine_sim
    
    # 4. Filter berdasarkan difficulty dan ambil top 5
    results = temp_df[temp_df['course_difficulty'].str.lower() == difficulty.lower()]
    results = results.sort_values(by='similarity_score', ascending=False).head(5)
    
    # 5. Kembalikan dalam bentuk list of dictionary (JSON)
    return results[['course_title', 'course_organization', 'course_rating', 'course_difficulty']].to_dict(orient="records")

@app.get("/")
def home():
    return {"message": "Welcome to AI Learning Path API. Go to /docs for testing."}