import os
import re
from typing import List, Tuple

# Попробуем импортировать библиотеки для PDF, если их нет — не страшно
try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

class SimpleRAG:
    """Простой поиск по документам без тяжёлых векторных баз."""
    
    def __init__(self, knowledge_dir: str = "knowledge"):
        self.knowledge_dir = knowledge_dir
        self.chunks: List[str] = []
        self._load_documents()
    
    def _load_documents(self):
        if not os.path.exists(self.knowledge_dir):
            os.makedirs(self.knowledge_dir, exist_ok=True)
            print(f"Папка {self.knowledge_dir} создана. Положите в неё книги.")
            return
        
        for filename in os.listdir(self.knowledge_dir):
            filepath = os.path.join(self.knowledge_dir, filename)
            text = ""
            
            if filename.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8") as f:
                    text = f.read()
            elif filename.endswith(".pdf") and PyPDF2:
                try:
                    reader = PyPDF2.PdfReader(filepath)
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                except Exception as e:
                    print(f"Не удалось прочитать {filename}: {e}")
                    continue
            
            if text:
                # Разбиваем на абзацы и фильтруем слишком короткие
                paragraphs = [p.strip() for p in text.split('\n') if len(p.strip()) > 50]
                # Если абзацев мало, бьём по предложениям
                if len(paragraphs) < 3:
                    sentences = re.split(r'(?<=[.!?])\s+', text)
                    paragraphs = [s.strip() for s in sentences if len(s.strip()) > 20]
                self.chunks.extend(paragraphs)
        
        print(f"Загружено {len(self.chunks)} фрагментов знаний.")
    
    def search(self, query: str, top_k: int = 3) -> str:
        """Находит самые релевантные фрагменты по ключевым словам."""
        if not self.chunks:
            return ""
        
        # Простой поиск: считаем, сколько слов из запроса есть в каждом чанке
        query_words = set(re.findall(r'\w+', query.lower()))
        scored_chunks = []
        
        for chunk in self.chunks:
            chunk_words = set(re.findall(r'\w+', chunk.lower()))
            score = len(query_words & chunk_words)
            if score > 0:
                scored_chunks.append((score, chunk))
        
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_chunks = scored_chunks[:top_k]
        return "\n---\n".join(chunk for _, chunk in top_chunks)