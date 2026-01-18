# chatbot_milvus.py (Versi Hybrid - LENGKAP)
import os
import pickle
import re
from dotenv import load_dotenv
from pymilvus import connections, Collection
from sentence_transformers import SentenceTransformer
from groq import Groq

# --- 1. KONFIGURASI DAN INISIALISASI ---
load_dotenv()

ZILLIZ_URI = os.getenv("ZILLIZ_URI")
ZILLIZ_TOKEN = os.getenv("ZILLIZ_TOKEN")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME")

if not all([ZILLIZ_URI, ZILLIZ_TOKEN, GROQ_API_KEY, EMBEDDING_MODEL_NAME]):
    raise ValueError("Pastikan semua variabel di file .env sudah diisi dengan benar.")

print(f"[INFO] Memuat model embedding: {EMBEDDING_MODEL_NAME}")
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

print("[INFO] Menghubungkan ke klien Groq...")
groq_client = Groq(api_key=GROQ_API_KEY)

# --- 2. MUAT DATA PETA (LOOKUP) DARI FILE PKL ---
print("[INFO] Memuat data peta dari data_migrasi.pkl...")
try:
    with open("data_migrasi.pkl", "rb") as f:
        data_migrasi = pickle.load(f)
    data_lookup = {item['chunk_id']: item for item in data_migrasi}
    print(f"[INFO] Berhasil memuat {len(data_lookup)} entitas ke dalam memori.")
except Exception as e:
    print(f"[ERROR] Gagal membaca file data_migrasi.pkl: {e}")
    data_lookup = {}

# --- 3. FUNGSI KONEKSI MILVUS ---
def connect_to_milvus():
    """Menghubungkan ke cluster Milvus/Zilliz Cloud."""
    try:
        connections.connect(
            alias="default",
            uri=ZILLIZ_URI,
            token=ZILLIZ_TOKEN
        )
        print("[INFO] Berhasil terhubung ke Milvus/Zilliz Cloud.")
        return True
    except Exception as e:
        print(f"[ERROR] Gagal terhubung ke Milvus: {e}")
        return False

# --- 4. FUNGSI PENCARIAN HYBRID ---
def keyword_search(query: str, top_k: int = 5):
    """
    Melakukan pencarian kata kunci sederhana pada data di memori.
    """
    keywords = query.lower().split()
    results = []
    
    for chunk_id, data in data_lookup.items():
        text = data.get("text", "").lower()
        score = sum(1 for keyword in keywords if keyword in text)
        if score > 0:
            results.append({"data": data, "score": score})
    
    results.sort(key=lambda x: x["score"], reverse=True)
    return [r["data"] for r in results[:top_k]]

def search_similar_documents(query: str, collection_name: str, top_k: int = 5):
    """
    Melakukan pencarian hybrid: Keyword Search dulu, lalu Vector Search.
    """
    print("   -> Melakukan pencarian kata kunci...")
    keyword_results = keyword_search(query, top_k)
    
    if len(keyword_results) >= 2:
        print("   -> Hasil kata kunci cukup relevan, menggunakan hasil ini.")
        return [{"text": res.get("text"), "source": res.get("source")} for res in keyword_results]
    
    print("   -> Hasil kata kunci kurang, melakukan pencarian vektor...")
    try:
        query_vector = embedding_model.encode([query]).tolist()
        collection = Collection(collection_name)
        collection.load()
        
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        results = collection.search(
            data=query_vector,
            anns_field="vector",
            param=search_params,
            limit=top_k,
            output_fields=["chunk_id"]
        )
        
        retrieved_docs = []
        for hit in results[0]:
            chunk_id = hit.entity.get("chunk_id")
            if chunk_id and chunk_id in data_lookup:
                full_data = data_lookup[chunk_id]
                retrieved_docs.append({
                    "text": full_data.get("text"),
                    "source": full_data.get("source"),
                    "distance": hit.distance
                })
        return retrieved_docs
    except Exception as e:
        print(f"[ERROR] Gagal melakukan pencarian vektor: {e}")
        return []

# --- 5. FUNGSI GENERASI JAWABAN ---
def generate_answer_with_llm(query: str, context_docs: list):
    if not context_docs:
        return "Maaf, saya tidak menemukan informasi yang relevan di database untuk menjawab pertanyaan Anda."
    
    context_text = "\n\n".join([doc["text"] for doc in context_docs])
    
    prompt = f"""
    Kamu adalah asisten AI yang menjawab pertanyaan berdasarkan **hanya** konteks yang diberikan.
    Jawablah dengan ringkas, jelas, dan hanya menggunakan informasi dari konteks.
    Jika jawaban tidak ditemukan dalam konteks, katakan dengan sopan "Maaf, saya tidak menemukan informasi tersebut dalam dokumen."

    Konteks:
    ---
    {context_text}
    ---

    Pertanyaan: {query}

    Jawaban:
    """

    try:
        chat_completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "Anda adalah asisten cerdas yang menjawab berdasarkan dokumen."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        return f"Terjadi kesalahan saat menghasilkan jawaban: {e}"

# --- 6. FUNGSI UTAMA ---
def main():
    COLLECTION_NAME = "rag_embedding_v2"
    
    if not connect_to_milvus():
        return

    print("\n========================================")
    print("  Chatbot RAG Hybrid (Keyword + Vector)")
    print("  Ketik 'keluar' untuk menghentikan.")
    print("========================================")

    while True:
        query = input("\nAnda: ")
        if query.lower() in ["keluar", "exit", "quit"]:
            print("Sampai jumpa!")
            break
        
        if not query.strip():
            continue

        print("\n🤖 Bot: Mencari informasi yang relevan...")
        retrieved_docs = search_similar_documents(query, collection_name=COLLECTION_NAME)
        
        if not retrieved_docs:
            final_answer = "Maaf, saya tidak menemukan informasi yang relevan di database untuk menjawab pertanyaan Anda."
        else:
            final_answer = generate_answer_with_llm(query, retrieved_docs)
        
        print(f"\n🤖 Bot: {final_answer}")
        
        if retrieved_docs:
            print("\n📚 Sumber yang digunakan:")
            for i, doc in enumerate(retrieved_docs):
                source_text = doc.get('source', 'Sumber tidak diketahui')
                print(f"  [{i+1}] Dari: {source_text}")

if __name__ == "__main__":
    main()