import os
import sys
import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import re
import uuid
import json
import ast

try:
    from core.milvus_handler import MilvusHandler
    from core.json_loader import JSONCorpusLoader
    from core.llm_answer import LLMAnswerGenerator
    from config_loader import load_config
    from sentence_transformers import SentenceTransformer, CrossEncoder
except ImportError as e:
    messagebox.showerror("Import Error", f"Gagal mengimpor modul: {e}\nPastikan 'sentence-transformers' terinstall.")
    sys.exit(1)

# --- KONFIGURASI ---
EMBEDDING_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
RERANKER_MODEL_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
BASE_OUTPUT_DIR = "/home/aam-imanullah/milvus/output"
MAX_HISTORY_TURNS = 5
ENUMERATION_SEARCH_TOP_K =50 # Ambil lebih banyak hasil untuk query enumerasi

# --- DAFTAR KATA KUNCI UNTUK PERCAKAPAN UMUM ---
CONVERSATIONAL_KEYWORDS = [
    "hai", "halo", "apa kabar", "selamat pagi", "selamat siang", "selamat sore", "selamat malam",
    "terima kasih", "makasih", "thanks", "siapa kamu", "kamu siapa", "apa ini", "bantuan", "help",
    "apa yang bisa kamu lakukan", "sampai jumpa", "dadah"
]

class ChatbotGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("RAG Chatbot v16.1 (with Enumeration Query)")
        self.root.geometry("1000x750")
        self.root.resizable(True, True)

        self.milvus = None
        self.corpus_loader = None
        self.llm_generator = None
        self.embedding_model = None
        self.reranker_model = None
        self.conversation_history = []

        self.setup_gui()
        self.log_message("GUI initialized. System startup...")
        threading.Thread(target=self.setup_components, daemon=True).start()

    def setup_gui(self):
        header_frame = tk.Frame(self.root, bg="#ffffff", pady=15)
        header_frame.pack(fill="x")
        tk.Label(header_frame, text="Chatbot Dokumen Cerdas", font=("Segoe UI", 16, "bold"), bg="#ffffff", fg="#333").pack()
        tk.Label(header_frame, text="Fitur: Natural Conversation + Contextual Memory + Comparison + Proactive Assistance + Enumeration", font=("Segoe UI", 9), bg="#ffffff", fg="#666").pack()

        input_frame = tk.Frame(self.root, pady=10)
        input_frame.pack(fill="x", padx=20)

        self.entry = tk.Entry(input_frame, font=("Segoe UI", 12), bd=2, relief="groove")
        self.entry.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.entry.bind("<Return>", self.send_query)

        self.send_button = tk.Button(input_frame, text="Kirim", command=self.send_query, bg="#007ACC", fg="white", font=("Segoe UI", 11, "bold"), padx=25, bd=0)
        self.send_button.pack(side="right", padx=(0, 10))

        self.clear_button = tk.Button(input_frame, text="Percakapan Baru", command=self.clear_conversation, bg="#f44336", fg="white", font=("Segoe UI", 10, "bold"), padx=15, bd=0)
        self.clear_button.pack(side="right")

        chat_frame = tk.Frame(self.root)
        chat_frame.pack(fill="both", expand=True, padx=20, pady=10)

        self.chat_history = scrolledtext.ScrolledText(chat_frame, wrap=tk.WORD, state="disabled", font=("Segoe UI", 11), padx=15, pady=15, bd=0)
        self.chat_history.pack(fill="both", expand=True)

        self.chat_history.tag_config("user", foreground="#1565C0", justify="right", font=("Segoe UI", 11, "bold"), rmargin=10)
        self.chat_history.tag_config("bot", foreground="#212121", justify="left", lmargin1=10, lmargin2=10)
        self.chat_history.tag_config("source_header", foreground="#E65100", font=("Segoe UI", 10, "bold"), spacing3=10, lmargin1=10)
        self.chat_history.tag_config("ref_text", foreground="#424242", font=("Consolas", 10, "bold"), lmargin1=25, lmargin2=10, spacing1=5)
        self.chat_history.tag_config("link_full", foreground="#2E7D32", font=("Segoe UI", 9, "bold"), lmargin1=40)
        self.chat_history.tag_config("link_crop", foreground="#1976D2", font=("Segoe UI", 9), lmargin1=40)
        self.chat_history.tag_config("more_info", foreground="#9E9E9E", font=("Segoe UI", 8, "italic"), lmargin1=40)
        self.chat_history.tag_config("bold_sender", font=("Segoe UI", 11, "bold"))
        self.chat_history.tag_config("suggestion_link", foreground="#0277BD", font=("Segoe UI", 10, "italic"), lmargin1=25, spacing1=5)
        
        for tag in ["link_full", "link_crop", "suggestion_link"]:
            self.chat_history.tag_bind(tag, "<Enter>", lambda e: self.chat_history.config(cursor="hand2"))
            self.chat_history.tag_bind(tag, "<Leave>", lambda e: self.chat_history.config(cursor=""))

    # --- SISTEM DAN MANAJEMEN PERCAKAPAN ---

    def log_message(self, message: str):
        print(f"[LOG] {message}")
        self.update_chat_history("🤖 Sistem", f"Status: {message}", "bot")

    def setup_components(self):
        try:
            self.log_message("Loading configuration...")
            config = load_config()
            milvus_config = config['milvus']
            
            self.log_message(f"Loading AI Models...")
            self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            self.reranker_model = CrossEncoder(RERANKER_MODEL_NAME)
            self.log_message("AI Models loaded.")

            self.milvus = MilvusHandler(milvus_config)
            
            if not os.path.exists(BASE_OUTPUT_DIR):
                 self.log_message(f"WARNING: Path {BASE_OUTPUT_DIR} tidak ditemukan.")
            
            self.corpus_loader = JSONCorpusLoader(BASE_OUTPUT_DIR)
            self.log_message(f"Total Pages Loaded: {len(self.corpus_loader.corpus)}")
            
            self.llm_generator = LLMAnswerGenerator()
            
            self.entry.config(state="normal")
            self.send_button.config(state="normal")
            welcome_message = (
                "Halo! Saya adalah asisten AI Anda. Saya bisa:\n"
                "1. Menjawab pertanyaan berdasarkan dokumen.\n"
                "2. Membandingkan dua dokumen atau topik.\n"
                "3. Mengingat percakapan kita.\n"
                "4. Memberikan saran pertanyaan lanjutan.\n"
                "5. Membuat daftar lengkap dari item yang diminta.\n\n"
                "Ada yang bisa saya bantu?"
            )
            self.update_chat_history("🤖 Bot", welcome_message, "bot")

        except Exception as e:
            self.log_message(f"Error: {e}")
            messagebox.showerror("Startup Error", str(e))

    def _add_to_history(self, role: str, content: str):
        self.conversation_history.append({"role": role, "content": content})

    def _format_history_for_prompt(self) -> str:
        if not self.conversation_history:
            return ""
        
        recent_history = self.conversation_history[-(MAX_HISTORY_TURNS * 2):]
        
        formatted_lines = []
        for item in recent_history:
            role = "Pengguna" if item['role'] == 'user' else "Asisten"
            formatted_lines.append(f"{role}: {item['content']}")
        
        return "\n".join(formatted_lines)

    def clear_conversation(self):
        self.conversation_history = []
        self.chat_history.config(state="normal")
        self.chat_history.delete(1.0, tk.END)
        self.chat_history.config(state="disabled")
        self.update_chat_history("🤖 Bot", "Percakapan telah dihapus. Mari mulai sesi baru!", "bot")
        self.log_message("Conversation history cleared.")

    # --- FITUR BARU: ENUMERATION QUERY ---

    def _classify_query_type(self, query: str) -> str:
        """Mengklasifikasikan query apakah meminta daftar (ENUMERATION) atau fakta tunggal (FACT)."""
        enumeration_keywords = [
            "siapa saja", "apa saja", "daftar", "semua", "seluruh", "kumpulan", "berikut", "sebutkan"
        ]
        query_lower = query.lower()
        if any(keyword in query_lower for keyword in enumeration_keywords):
            return "ENUMERATION"
        return "FACT"

    def _process_enumeration_query(self, query: str):
        """Memproses query yang meminta daftar lengkap dengan pencarian yang lebih luas."""
        self.log_message(f"Processing ENUMERATION query: {query}")
        
        # 1. Lakukan pencarian dengan top_k yang jauh lebih besar
        all_hits = []
        seen_ids = set()

        # Pencarian keyword
        keyword_hits = self._keyword_search(query)
        for hit in keyword_hits:
            meta = hit.get('metadata', {})
            uid = f"{meta.get('source_file')}_{meta.get('page')}"
            if uid not in seen_ids:
                all_hits.append(hit)
                seen_ids.add(uid)
        
        # Pencarian vektor dengan top_k besar
        query_vector = self.embedding_model.encode(query).tolist()
        vector_hits_raw = self.milvus.search(query_vector, top_k=ENUMERATION_SEARCH_TOP_K)
        
        if vector_hits_raw:
            for hit in vector_hits_raw:
                extracted_hit = {}
                if isinstance(hit, dict): extracted_hit = hit
                elif hasattr(hit, 'entity'):
                    try:
                        entity = hit.entity
                        if hasattr(entity, 'to_dict'): entity = entity.to_dict()
                        extracted_hit = {'id': hit.id, 'distance': hit.distance, 'text': entity.get('text'), 'metadata': entity.get('metadata')}
                    except: continue
                
                if not extracted_hit.get('text'): continue
                meta = extracted_hit.get('metadata', {})
                source = meta.get('source_file')
                if not source: continue
                uid = f"{source}_{meta.get('page')}"
                if uid not in seen_ids:
                    all_hits.append(extracted_hit)
                    seen_ids.add(uid)
        
        if not all_hits:
            answer = "Maaf, tidak ada dokumen ditemukan untuk pertanyaan tersebut."
            self.display_answer_and_sources(answer, [])
            return

        # 2. Rerank semua hasil (meskipun banyak)
        reranked_hits = self._ai_rerank_results(query, all_hits)

        # 3. Buat konteks gabungan dari SEMUA hasil yang relevan
        context_list = []
        for hit in reranked_hits:
            # Untuk enumerasi, kita ambil seluruh teks tanpa batasan jumlah
            raw_text = hit.get('text', '')
            meta = hit.get('metadata', {})
            source_info = f"[Sumber: {meta.get('source_file')} Halaman {meta.get('page')}]"
            context_list.append(f"{source_info}\n{raw_text}")
        
        full_context = "\n\n".join(context_list)
        
        # 4. Gunakan prompt agregasi khusus
        prompt = self._build_aggregation_prompt(query, full_context)
        
        answer = self.llm_generator.generate_answer(query, prompt)
        
        # 5. Tampilkan jawaban dan sumber (ambil 10 teratas untuk ditampilkan)
        self.display_answer_and_sources(answer, reranked_hits[:10])


    def _build_aggregation_prompt(self, query: str, context: str) -> str:
        """Membangun prompt khusus untuk mengagregasi informasi menjadi daftar."""
        return f"""Tugas Anda adalah menjadi agregator informasi yang teliti. Dari kumpulan teks dokumen di bawah ini, ekstrak SEMUA item yang relevan dengan permintaan pengguna.

Permintaan Pengguna: '{query}'

Konteks Dokumen:
{context}

INSTRUKSI:
1. Baca SEMUA konteks dengan sangat teliti. Jangan lewatkan informasi.
2. Temukan dan kumpulkan SEMUA entitas (nama, topik, item, dll.) yang cocok dengan permintaan.
3. Jawaban harus berupa daftar yang lengkap dan komprehensif.
4. Jika ada duplikat, gabungkan menjadi satu.
5. Keluarkan jawaban HANYA dalam bentuk daftar (bullet points) tanpa teks pembuka atau penutup.

Contoh format jawaban:
- Item A
- Item B
- Item C
"""

    # --- FITUR LAMA: PROACTIVE ASSISTANCE (DIPERBAIKI) ---

    def _generate_fallback_suggestions(self, raw_text: str) -> list:
        """Mencoba mengekstrak saran dari teks mentah jika parsing gagal."""
        questions = re.findall(r'[^.!?]*\?', raw_text)
        if questions:
            return [q.strip() for q in questions if q.strip()][:3]
        return [
            "Bisa jelaskan lebih detail tentang topik ini?",
            "Apa implikasi dari informasi ini?",
            "Apakah ada contoh kasus yang relevan?"
        ]

    def _generate_proactive_suggestions(self, original_query: str, context: str) -> list:
        """
        Menghasilkan saran pertanyaan lanjutan berdasarkan query dan konteks.
        """
        prompt = f"""Anda adalah asisten AI. Tugas Anda adalah membuat 3 (tiga) saran pertanyaan lanjutan yang relevan berdasarkan konteks yang diberikan.
        ATURAN PENTING:
        1. Jawaban HARUS berupa sebuah list Python yang valid.
        2. Setiap elemen dalam list adalah sebuah string yang merupakan pertanyaan.
        3. Jangan gunakan nomor atau format lain, hanya list Python.
        4. Pertanyaan harus spesifik dan bisa dijawab oleh dokumen.

        CONTOH FORMAT YANG BENAR:
        ['Apa topik utama dari dokumen X?', 'Kebijakan apa yang berubah di tahun Y?', 'Siapa yang bertanggung jawab atas Z?']

        ---
        Pertanyaan Pengguna: {original_query}

        ---
        Konteks Dokumen Relevan:
        {context[:2000]}

        ---
        Saran Pertanyaan Lanjutan (HANYA keluarkan list Python-nya saja, tanpa teks tambahan):
        """
        
        try:
            suggestions_text = self.llm_generator.generate_answer("", prompt).strip()
            if suggestions_text.startswith("```python"):
                suggestions_text = suggestions_text.replace("```python", "").replace("```", "").strip()
            
            suggestions = ast.literal_eval(suggestions_text)
            if isinstance(suggestions, list) and all(isinstance(s, str) for s in suggestions):
                return suggestions
        except (SyntaxError, ValueError) as e:
            print(f"[WARNING] Gagal parsing saran dari LLM: {e}. Respons mentah: {suggestions_text}")
            return self._generate_fallback_suggestions(suggestions_text)
        except Exception as e:
            print(f"[ERROR] Gagal menghasilkan saran: {e}")
            return []
        
        return []

    def _fill_suggestion(self, text: str):
        """Mengisi kotak input dengan teks saran yang diklik."""
        self.entry.delete(0, tk.END)
        self.entry.insert(0, text)
        self.entry.focus()

    # --- FITUR LAMA: MANAJER PERCAKAPAN DASAR ---

    def _is_conversational_query(self, query: str) -> bool:
        query_lower = query.lower()
        for keyword in CONVERSATIONAL_KEYWORDS:
            if keyword in query_lower:
                return True
        return False

    def _generate_conversational_response(self, query: str) -> str:
        query_lower = query.lower()
        
        if any(kw in query_lower for kw in ["hai", "halo"]):
            return "Halo! Ada yang bisa saya bantu terkait dokumen Anda hari ini?"
        if any(kw in query_lower for kw in ["apa kabar"]):
            return "Kabar saya baik, terima kasih! Saya siap membantu Anda mencari informasi dari dokumen."
        if any(kw in query_lower for kw in ["terima kasih", "makasih", "thanks"]):
            return "Sama-sama! Senang bisa membantu. Jika ada pertanyaan lain, jangan ragu untuk bertanya."
        if any(kw in query_lower for kw in ["siapa kamu", "kamu siapa"]):
            return "Saya adalah asisten AI cerdas yang dirancang untuk membantu Anda mencari, membandingkan, dan menganalisis informasi dari dokumen perusahaan."
        if any(kw in query_lower for kw in ["apa yang bisa kamu lakukan", "bantuan", "help"]):
            return ("Saya bisa membantu Anda dengan:\n"
                    "1. Menjawab pertanyaan berdasarkan dokumen.\n"
                    "2. Membandingkan dua dokumen atau topik.\n"
                    "3. Mengingat percakapan kita dalam sesi ini.\n\n"
                    "Coba tanyakan sesuatu!")
        if any(kw in query_lower for kw in ["sampai jumpa", "dadah"]):
            return "Sampai jumpa! Semoga harimu menyenangkan."
            
        return "Maaf, saya tidak yakin maksud Anda. Saya dirancang untuk membantu pertanyaan seputar dokumen. Coba ajukan pertanyaan atau katakan 'bantuan' untuk melihat apa yang bisa saya lakukan."

    # --- KONTROL ALUR & PERBANDINGAN (DIMODIFIKASI) ---

    def _is_comparison_query(self, query: str) -> bool:
        keywords = ["bandingkan", "perbedaan", "persamaan", "vs", "dibanding", "perubahan dari", "evolusi", "bedanya"]
        return any(keyword in query.lower() for keyword in keywords)

    def _extract_entities_for_comparison(self, query: str) -> list:
        query_lower = query.lower()
        separators = [" dan ", " vs ", " dengan ",", "]
        entities = []
        
        for sep in separators:
            if sep in query_lower:
                parts = query_lower.split(sep)
                if len(parts) >= 2:
                    part1 = parts[0].replace("bandingkan", "").strip()
                    part2 = parts[1].strip()
                    entities.extend([part1, part2])
                    break
        
        if not entities:
            match = re.search(r"dari (.+) ke (.+)", query_lower)
            if match:
                entities = [match.group(1), match.group(2)]
                
        return list(filter(None, list(set(entities))))

    def send_query(self, event=None):
        query = self.entry.get().strip()
        if not query or not self.milvus: return

        self._add_to_history("user", query)
        self.update_chat_history("👤 Anda", query, "user")
        self.entry.delete(0, tk.END)
        self.entry.config(state="disabled")
        self.send_button.config(state="disabled")
        self.root.config(cursor="watch")

        is_comparison = self._is_comparison_query(query)
        threading.Thread(target=self.process_query, args=(query, is_comparison), daemon=True).start()

    def process_query(self, query: str, is_comparison: bool):
        try:
            if not is_comparison and self._is_conversational_query(query):
                response = self._generate_conversational_response(query)
                self.display_answer_and_sources(response, [])
                self._add_to_history("bot", response)
                return

            if is_comparison:
                self.process_comparison_query(query)
            else:
                # --- GATEWAY BARU UNTUK ENUMERATION ---
                query_type = self._classify_query_type(query)
                if query_type == "ENUMERATION":
                    self._process_enumeration_query(query)
                else:
                    # --- PERBAIKAN DI SINI ---
                    self.process_standard_query(query)
                
        except Exception as e:
            print(f"ERROR: {e}")
            import traceback
            traceback.print_exc()
            self.update_chat_history("🤖 Bot", f"Terjadi kesalahan: {e}", "bot")
        finally:
            self.entry.config(state="normal")
            self.send_button.config(state="normal")
            self.root.config(cursor="")
            self.entry.focus()

    # --- LOGIKA QUERY STANDAR (DENGAN KONTEKS) ---

    def process_standard_query(self, query: str):
        all_hits = []
        seen_ids = set()

        keyword_hits = self._keyword_search(query)
        for hit in keyword_hits:
            meta = hit.get('metadata', {})
            uid = f"{meta.get('source_file')}_{meta.get('page')}"
            if uid not in seen_ids:
                all_hits.append(hit)
                seen_ids.add(uid)
        
        query_vector = self.embedding_model.encode(query).tolist()
        vector_hits_raw = self.milvus.search(query_vector, top_k=30) 
        
        if vector_hits_raw:
            for hit in vector_hits_raw:
                extracted_hit = {}
                if isinstance(hit, dict): extracted_hit = hit
                elif hasattr(hit, 'entity'):
                    try:
                        entity = hit.entity
                        if hasattr(entity, 'to_dict'): entity = entity.to_dict()
                        extracted_hit = {'id': hit.id, 'distance': hit.distance, 'text': entity.get('text'), 'metadata': entity.get('metadata')}
                    except: continue
                
                if not extracted_hit.get('text'): continue
                meta = extracted_hit.get('metadata', {})
                source = meta.get('source_file')
                if not source: continue
                uid = f"{source}_{meta.get('page')}"
                if uid not in seen_ids:
                    all_hits.append(extracted_hit)
                    seen_ids.add(uid)

        if not all_hits:
            answer = "Maaf, tidak ada dokumen ditemukan untuk pertanyaan tersebut."
            self.display_answer_and_sources(answer, [])
            return

        reranked_hits = self._ai_rerank_results(query, all_hits)
        
        final_hits = []
        if reranked_hits:
            final_hits.append(reranked_hits[0])
            for hit in reranked_hits[1:5]:
                if hit.get('rerank_score', -99) > 0.01:
                    final_hits.append(hit)

        context_list = []
        for hit in final_hits:
            raw_text = hit.get('text', '')
            meta = hit.get('metadata', {})
            source_info = f"[Sumber: {meta.get('source_file')} Halaman {meta.get('page')}]"
            context_list.append(f"{source_info}\n{raw_text}")
        
        full_context = "\n\n".join(context_list)
        
        history_string = self._format_history_for_prompt()
        prompt = self._build_contextual_prompt(query, history_string, full_context)
        
        answer = self.llm_generator.generate_answer(query, prompt)
        self.display_answer_and_sources(answer, final_hits)

    def _build_contextual_prompt(self, query: str, history: str, context: str) -> str:
        if history:
            prompt = f"""Kamu adalah asisten AI yang membantu pengguna menjawab pertanyaan berdasarkan dokumen. Gunakan riwayat percakapan untuk memahami konteks dari pertanyaan terbaru pengguna.

---
RIWAYAT PERCAKAPAN SEBELUMNYA:
{history}

---
PERTANYAAN TERBARU PENGGUNA:
{query}

---
INFORMASI DARI DOKUMEN YANG RELEVAN:
{context}

---
Berdasarkan riwayat dan informasi dokumen di atas, jawablah pertanyaan terbaru pengguna secara jelas dan ringkas. Jika pertanyaan terkait dengan topik sebelumnya, jelaskan hubungannya."""
        else:
            prompt = f"Jawab pertanyaan berikut berdasarkan konteks yang diberikan.\n\nPertanyaan: {query}\n\nKonteks:\n{context}\n\nJawaban:"
        return prompt

    # --- LOGIKA QUERY PERBANDINGAN (DENGAN KONTEKS) ---

    def process_comparison_query(self, query: str):
        entities = self._extract_entities_for_comparison(query)
        if len(entities) < 2:
            answer = "Maaf, saya tidak yakin apa yang ingin Anda bandingkan. Tolong sebutkan dua dokumen atau topok."
            self.display_answer_and_sources(answer, [])
            return

        self.update_chat_history("🤖 Bot", f"Menganalisis perbandingan antara: **{entities[0]}** dan **{entities[1]}**...", "bot")
        
        all_comparison_contexts = {}
        all_comparison_sources = {}

        for entity in entities:
            self.log_message(f"Searching for context of: {entity}")
            all_hits = []
            seen_ids = set()
            
            keyword_hits = self._keyword_search(entity)
            for hit in keyword_hits:
                meta = hit.get('metadata', {})
                uid = f"{meta.get('source_file')}_{meta.get('page')}"
                if uid not in seen_ids:
                    all_hits.append(hit)
                    seen_ids.add(uid)
            
            query_vector = self.embedding_model.encode(entity).tolist()
            vector_hits_raw = self.milvus.search(query_vector, top_k=15)
            if vector_hits_raw:
                for hit in vector_hits_raw:
                    extracted_hit = {}
                    if isinstance(hit, dict): extracted_hit = hit
                    elif hasattr(hit, 'entity'):
                        try:
                            entity_data = hit.entity
                            if hasattr(entity_data, 'to_dict'): entity_data = entity_data.to_dict()
                            extracted_hit = {'id': hit.id, 'distance': hit.distance, 'text': entity_data.get('text'), 'metadata': entity_data.get('metadata')}
                        except: continue
                    
                    if not extracted_hit.get('text'): continue
                    meta = extracted_hit.get('metadata', {})
                    source = meta.get('source_file')
                    if not source: continue
                    uid = f"{source}_{meta.get('page')}"
                    if uid not in seen_ids:
                        all_hits.append(extracted_hit)
                        seen_ids.add(uid)
            
            reranked_hits = self._ai_rerank_results(entity, all_hits)
            
            context_list = []
            for hit in reranked_hits[:3]:
                context_list.append(hit.get('text', ''))
            
            all_comparison_contexts[entity] = "\n\n".join(context_list)
            all_comparison_sources[entity] = reranked_hits[:3]

        history_string = self._format_history_for_prompt()
        prompt = self._build_comparison_prompt(query, history_string, all_comparison_contexts)
        answer = self.llm_generator.generate_answer("", prompt)
        
        self.display_comparison_answer(answer, all_comparison_sources)

    def _build_comparison_prompt(self, original_query: str, history: str, contexts: dict) -> str:
        entity_keys = list(contexts.keys())
        context1 = contexts.get(entity_keys[0], 'Informasi tidak ditemukan.')
        context2 = contexts.get(entity_keys[1], 'Informasi tidak ditemukan.')

        prompt = f"""Kamu adalah asisten AI yang ahli dalam menganalisis dokumen. Gunakan riwayat percakapan untuk memahami konteks dari permintaan perbandingan ini.

---
RIWAYAT PERCAKAPAN SEBELUMNYA:
{history}

---
PERMINTAAN PERBANDINGAN PENGGUNA:
{original_query}

---
INFORMASI DARI SUMBER PERTAMA ({entity_keys[0]}):
{context1}

---
INFORMASI DARI SUMBER KEDUA ({entity_keys[1]}):
{context2}

---
Berdasarkan riwayat dan informasi di atas, buatlah analisis perbandingan yang terstruktur dengan jelas dalam Bahasa Indonesia:
1.  **Persamaan Utama:** Jelaskan titik-titik yang sama antara kedua sumber.
2.  **Perbedaan Kunci:** Jelaskan perbedaan signifikan secara point-by-point.
3.  **Analisis Perubahan/Tren:** Jelaskan implikasi atau tren dari perbedaan tersebut.

Jawaban harus ringkas, objektif, dan hanya berdasarkan informasi yang diberikan."""
        return prompt

    def display_comparison_answer(self, answer: str, all_sources: dict):
        self.display_answer_and_sources(answer, [])
        
        self.chat_history.config(state="normal")
        self.chat_history.insert(tk.END, "\n" + "─"*60 + "\n", "separator") 
        self.chat_history.insert(tk.END, "📚 SUMBER PERBANDINGAN\n", "source_header")
        self.chat_history.config(state="disabled")

        for entity_name, sources in all_sources.items():
            self.update_chat_history("", f"--- Sumber untuk: {entity_name} ---", "ref_text")
            for source in sources:
                metadata = source.get('metadata', {})
                source_file = metadata.get('source_file', 'Unknown')
                page_num = metadata.get('page', '?')
                self.update_chat_history("", f"     📄 {source_file} (Hal. {page_num})", "more_info")
            self.update_chat_history("", "", "bot")

        self.update_chat_history("", "\n", "bot")

    # --- FUNGSI-FUNGSI PENDUKUNG ---

    def _keyword_search(self, query: str):
        hits = []
        stop_words = ["siapa", "siapakah", "apa", "apakah", "dimana", "yang", "dan", "atau", "adalah", "itu", "ini", "jelaskan", "tentang"]
        query_tokens = [w.lower() for w in re.split(r'\W+', query) if w.lower() and w.lower() not in stop_words]
        
        if not query_tokens: return []

        for key, data_list in self.corpus_loader.corpus.items():
            source_file, page_num = key
            filename_clean = os.path.splitext(source_file)[0].lower()
            full_page_text = "\n".join([str(item.get('text', '')) for item in data_list])
            full_page_text_lower = full_page_text.lower()
            
            matches = 0
            for token in query_tokens:
                if token in full_page_text_lower: matches += 1
                if token in filename_clean: matches += 5
                if token in ["struktur", "organisasi"] and "so" in filename_clean.split(): matches += 5

            if matches > 0:
                doc_type_hint = ""
                if "so" in filename_clean or "struktur" in filename_clean:
                    doc_type_hint = "(DOKUMEN INI ADALAH BAGAN STRUKTUR ORGANISASI. DAFTAR DI BAWAH ADALAH JABATAN-JABATANNYA)"
                contextual_text = f"Dokumen: {source_file} {doc_type_hint}\nIsi:\n{full_page_text}"
                hits.append({
                    'id': str(uuid.uuid4()),
                    'text': contextual_text,
                    'metadata': {'source_file': source_file, 'page': page_num},
                    'is_keyword_hit': True,
                    'rerank_score': 10.0 + matches
                })
        return hits

    def _ai_rerank_results(self, query: str, hits: list):
        if not hits: return []
        valid_hits = [h for h in hits if isinstance(h, dict) and 'text' in h]
        if not valid_hits: return []

        passage_pairs = [[query, hit.get('text', '')[:1500]] for hit in valid_hits]
        try:
            scores = self.reranker_model.predict(passage_pairs)
            for i, hit in enumerate(valid_hits): hit['rerank_score'] = float(scores[i])
            valid_hits.sort(key=lambda x: x['rerank_score'], reverse=True)
        except Exception as e:
            print(f"[WARNING] Rerank error: {e}")
            return valid_hits 
        return valid_hits

    def _clean_text(self, text):
        if not text: return ""
        return " ".join(str(text).lower().split())

    def _calculate_match_score(self, milvus_text, node_text):
        clean_milvus = self._clean_text(milvus_text)
        clean_node = self._clean_text(node_text)
        if not clean_milvus or not clean_node: return 0.0
        if clean_milvus in clean_node or clean_node in clean_milvus: return 1.0 
        sentences = re.split(r'[.!?\n]', milvus_text)
        for sent in sentences:
            sent_clean = self._clean_text(sent)
            if len(sent_clean.split()) >= 4 and sent_clean in clean_node: return 0.9 
        return 0.0

    def display_answer_and_sources(self, answer: str, sources: list):
        self.update_chat_history("🤖 Bot", answer, "bot")
        self._add_to_history("bot", answer)
        
        if not sources: return 

        self.chat_history.config(state="normal")
        self.chat_history.insert(tk.END, "\n" + "─"*60 + "\n", "separator") 
        self.chat_history.insert(tk.END, "📚 BUKTI DOKUMEN & GAMBAR RELEVAN\n", "source_header")
        self.chat_history.config(state="disabled")
        
        processed_pages = set() 
        ref_counter = 1 

        for source in sources:
            milvus_text_raw = str(source.get('text', '')).strip()
            metadata = source.get('metadata', {})
            source_file = metadata.get('source_file')
            if not source_file:
                doc_src = source.get('document_source')
                source_file = f"{doc_src}.pdf" if doc_src else "Unknown.pdf"
            
            try: page_num = int(metadata.get('page', 1))
            except: page_num = 1

            page_key = (source_file, page_num)
            if page_key in processed_pages: continue 
            processed_pages.add(page_key)

            score_val = source.get('rerank_score', 0)
            score_str = f"{score_val:.2f}"
            ref_header = f"[{ref_counter}] {source_file} (Hal. {page_num}) (Relevansi: {score_str})"
            self.update_chat_history("", ref_header, "ref_text")

            folder_name = os.path.splitext(source_file)[0]
            json_filename = f"{folder_name}_o_dt.json"
            json_path = os.path.join(BASE_OUTPUT_DIR, folder_name, json_filename)
            images_dir = os.path.join(BASE_OUTPUT_DIR, folder_name, "images")
            
            matched_images = []
            full_page_candidates = []

            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        ocr_details = data.get('ocr_details', [])
                        
                        for item in ocr_details:
                            if item.get('page') != page_num: continue
                            img_id = item.get('image_id', '')
                            node_text = item.get('text', '').strip()
                            
                            if "full" in img_id.lower() or "full page" in node_text.lower():
                                full_page_candidates.append(img_id)
                                continue
                            
                            match_score = self._calculate_match_score(milvus_text_raw, node_text)
                            if match_score > 0.4:
                                img_path = os.path.join(images_dir, f"{img_id}.png")
                                if os.path.exists(img_path):
                                    matched_images.append({'id': img_id, 'text': node_text, 'path': img_path, 'score': match_score})
                except Exception as e:
                    print(f"[ERROR JSON] {e}")

            matched_images.sort(key=lambda x: x['score'], reverse=True)
            shown_count = 0
            if matched_images:
                for img_data in matched_images:
                    if shown_count >= 3: break 
                    label_clean = img_data['text'][:60].replace('\n', ' ').strip()
                    if len(label_clean) < 3: label_clean = "Lihat Potongan Gambar"
                    else: label_clean += "..."
                    self.update_chat_history("", f"     🎯 {label_clean}", "link_crop", img_data['path'])
                    shown_count += 1
            
            final_full_path = None
            for fid in full_page_candidates:
                path_check = os.path.join(images_dir, f"{fid}.png")
                if os.path.exists(path_check):
                    final_full_path = path_check
                    break
            
            if not final_full_path:
                guesses = [f"p{page_num}_full.png", f"page_{page_num}.png", f"{page_num}.png", f"p{page_num}_img_0.png"]
                for guess in guesses:
                    path_check = os.path.join(images_dir, guess)
                    if os.path.exists(path_check):
                        final_full_path = path_check
                        break

            if final_full_path:
                label_full = "📄 Lihat Halaman Penuh"
                if shown_count == 0: label_full += " (Klik untuk Buka Gambar)"
                self.update_chat_history("", f"     {label_full}", "link_full", final_full_path)
            
            if shown_count == 0 and not final_full_path:
                 self.update_chat_history("", f"     ❌ File gambar tidak ditemukan: {folder_name}/images/p{page_num}_full.png", "more_info")

            self.update_chat_history("", "", "bot") 
            ref_counter += 1

        if sources:
            context_for_suggestion = "\n\n".join([hit.get('text', '') for hit in sources])
            last_user_query = self.conversation_history[-2]['content'] if len(self.conversation_history) >= 2 else ""

            self.update_chat_history("🤖 Bot", "🤔 Mungkin Anda juga tertarik dengan:", "bot")

            suggestions = self._generate_proactive_suggestions(last_user_query, context_for_suggestion)
            
            for suggestion in suggestions:
                self.update_chat_history("", f"   💡 {suggestion}", "suggestion_link", suggestion)
            
            self.update_chat_history("", "\n", "bot")

    def update_chat_history(self, sender: str, message: str, tag: str, link_path=None):
        self.chat_history.config(state="normal")
        if sender: self.chat_history.insert(tk.END, f"{sender}: ", "bold_sender" if sender == "👤 Anda" else "bot")
        
        if tag == "suggestion_link" and link_path:
            unique_tag_id = f"suggestion_{uuid.uuid4().hex}"
            self.chat_history.insert(tk.END, message + "\n", (tag, unique_tag_id))
            self.chat_history.tag_bind(unique_tag_id, "<Button-1>", lambda e, text=link_path: self._fill_suggestion(text))
            self.chat_history.tag_bind(unique_tag_id, "<Enter>", lambda e: self.chat_history.config(cursor="hand2"))
            self.chat_history.tag_bind(unique_tag_id, "<Leave>", lambda e: self.chat_history.config(cursor=""))
        elif tag.startswith("link") and link_path:
            unique_tag_id = f"hyperlink_{uuid.uuid4().hex}"
            self.chat_history.insert(tk.END, message + "\n", (tag, unique_tag_id))
            self.chat_history.tag_bind(unique_tag_id, "<Button-1>", lambda e, p=link_path: self.open_specific_link(p))
            self.chat_history.tag_bind(unique_tag_id, "<Enter>", lambda e: self.chat_history.config(cursor="hand2"))
            self.chat_history.tag_bind(unique_tag_id, "<Leave>", lambda e: self.chat_history.config(cursor=""))
        else:
            self.chat_history.insert(tk.END, f"{message}\n", tag)
        
        self.chat_history.config(state="disabled")
        self.chat_history.see(tk.END)

    def open_specific_link(self, file_path):
        try: os.startfile(file_path)
        except Exception as e: messagebox.showerror("Error", f"Tidak dapat membuka file: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ChatbotGUI(root)
    root.mainloop()