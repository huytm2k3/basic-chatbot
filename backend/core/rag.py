# backend/core/rag.py
import os
import json
import pickle
from typing import List, Dict, Any
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.document_loaders import TextLoader, PDFLoader, JSONLoader
from loguru import logger

class RAGSystem:
    def __init__(self, embedding_model: str = None):
        """Initialize RAG System với Vietnamese embedding model"""
        self.embedding_model_name = embedding_model or "bkai-foundation-models/vietnamese-bi-encoder"
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        
        try:
            self.embedder = SentenceTransformer(self.embedding_model_name)
            self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
        except Exception as e:
            logger.warning(f"Failed to load {self.embedding_model_name}, using backup model")
            self.embedder = SentenceTransformer("sentence-transformers/xlm-r-100langs-bert-base-nli-stsb-mean-tokens")
            self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
        
        # Initialize FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.documents = []
        self.metadata = []
        
        # Text splitter for Vietnamese
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            keep_separator=False
        )
        
        # Paths
        self.vectorstore_path = Path("./data/vectorstore")
        self.vectorstore_path.mkdir(parents=True, exist_ok=True)
        
    def load_documents(self, directory: str) -> List[Dict]:
        """Load documents từ thư mục"""
        documents = []
        supported_extensions = {'.txt', '.pdf', '.json', '.md'}
        
        for file_path in Path(directory).rglob('*'):
            if file_path.suffix in supported_extensions:
                try:
                    if file_path.suffix == '.txt' or file_path.suffix == '.md':
                        with open(file_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                            documents.append({
                                'content': content,
                                'source': str(file_path),
                                'type': 'text'
                            })
                    elif file_path.suffix == '.json':
                        with open(file_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                            # Assuming JSON has Q&A pairs
                            for item in data:
                                if 'question' in item and 'answer' in item:
                                    content = f"Câu hỏi: {item['question']}\nTrả lời: {item['answer']}"
                                    documents.append({
                                        'content': content,
                                        'source': str(file_path),
                                        'type': 'qa',
                                        'metadata': item.get('metadata', {})
                                    })
                    
                    logger.info(f"Loaded document: {file_path}")
                    
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        return documents
    
    def process_documents(self, documents: List[Dict]) -> None:
        """Process và index documents"""
        all_chunks = []
        all_metadata = []
        
        for doc in documents:
            # Split text into chunks
            chunks = self.text_splitter.split_text(doc['content'])
            
            for i, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadata.append({
                    'source': doc['source'],
                    'type': doc['type'],
                    'chunk_id': i,
                    'original_metadata': doc.get('metadata', {})
                })
        
        # Create embeddings
        logger.info(f"Creating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedder.encode(all_chunks, show_progress_bar=True)
        
        # Add to FAISS index
        self.index.add(np.array(embeddings).astype('float32'))
        self.documents.extend(all_chunks)
        self.metadata.extend(all_metadata)
        
        logger.info(f"Indexed {len(all_chunks)} chunks successfully")
        
    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Search for relevant documents"""
        # Create query embedding
        query_embedding = self.embedder.encode([query])
        
        # Search in FAISS
        distances, indices = self.index.search(
            np.array(query_embedding).astype('float32'), k
        )
        
        # Prepare results
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.documents):
                results.append({
                    'content': self.documents[idx],
                    'metadata': self.metadata[idx],
                    'score': float(distances[0][i])
                })
        
        return results
    
    def save(self) -> None:
        """Save index và documents"""
        # Save FAISS index
        faiss.write_index(self.index, str(self.vectorstore_path / "index.faiss"))
        
        # Save documents and metadata
        with open(self.vectorstore_path / "documents.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata
            }, f)
        
        logger.info(f"Saved vectorstore to {self.vectorstore_path}")
    
    def load(self) -> bool:
        """Load existing index và documents"""
        index_path = self.vectorstore_path / "index.faiss"
        docs_path = self.vectorstore_path / "documents.pkl"
        
        if index_path.exists() and docs_path.exists():
            try:
                # Load FAISS index
                self.index = faiss.read_index(str(index_path))
                
                # Load documents
                with open(docs_path, 'rb') as f:
                    data = pickle.load(f)
                    self.documents = data['documents']
                    self.metadata = data['metadata']
                
                logger.info(f"Loaded vectorstore with {len(self.documents)} documents")
                return True
                
            except Exception as e:
                logger.error(f"Error loading vectorstore: {e}")
                return False
        
        return False

# Test RAG system
if __name__ == "__main__":
    # Initialize RAG
    rag = RAGSystem()
    
    # Create sample data
    sample_data = [
        {
            "question": "Giờ làm việc của cửa hàng?",
            "answer": "Cửa hàng mở cửa từ 8h sáng đến 9h tối hàng ngày, kể cả cuối tuần."
        },
        {
            "question": "Chính sách đổi trả hàng?",
            "answer": "Quý khách có thể đổi trả hàng trong vòng 7 ngày kể từ ngày mua với hóa đơn và sản phẩm còn nguyên tem mác."
        },
        {
            "question": "Có giao hàng tận nơi không?",
            "answer": "Có, chúng tôi giao hàng miễn phí trong bán kính 5km và tính phí 10.000đ/km cho khoảng cách xa hơn."
        }
    ]
    
    # Save sample data
    os.makedirs("./data/raw", exist_ok=True)
    with open("./data/raw/sample_qa.json", 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)
    
    # Load and process documents
    documents = rag.load_documents("./data/raw")
    rag.process_documents(documents)
    
    # Test search
    results = rag.search("làm việc mấy giờ", k=3)
    for r in results:
        print(f"Score: {r['score']:.3f}")
        print(f"Content: {r['content']}")
        print("---")
    
    # Save for later use
    rag.save()