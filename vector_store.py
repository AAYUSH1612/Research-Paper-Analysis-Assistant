
import json
from pathlib import Path

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


class EmbeddingManager:

    def __init__(self, model_name="BAAI/bge-base-en"):

        print("Loading BGE model...")

        self.model = SentenceTransformer(model_name)

        self.dimension = int(
            self.model.get_sentence_embedding_dimension()
        )

        print("BGE model loaded.")
        print("Embedding dimension:", self.dimension)

    # Generate embeddings for paper chunks
    def generate_embeddings(self, texts):

        if not texts:
            return np.empty(
                (0, self.dimension),
                dtype=np.float32
            )

        embeddings = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

        return np.ascontiguousarray(
            embeddings,
            dtype=np.float32
        )

    # Generate embedding for user query
    def generate_query_embedding(self, query):

        query = (
            "Represent this sentence for searching "
            "relevant passages: " + query
        )

        return self.generate_embeddings([query])


class FaissVectorStore:

    def __init__(self, embedding_manager):

        self.embedding_manager = embedding_manager

        # Cosine similarity using normalized vectors
        self.index = faiss.IndexFlatIP(
            embedding_manager.dimension
        )

        self.documents = []

    # Store document chunks and embeddings
    def add_documents(self, documents):

        if not documents:
            return 0

        texts = [
            doc.page_content for doc in documents
        ]

        embeddings = (
            self.embedding_manager.generate_embeddings(texts)
        )

        self.index.add(embeddings)

        self.documents.extend(documents)

        return len(documents)

    # Retrieve relevant documents
    def search(self, query, k=5):

        if k <= 0:
            raise ValueError("k must be positive.")

        if self.index.ntotal == 0:
            return []

        query_embedding = (
            self.embedding_manager.generate_query_embedding(
                query
            )
        )

        k = min(k, self.index.ntotal)

        scores, indices = self.index.search(
            query_embedding,
            k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "score": float(score),
                "document": self.documents[int(idx)]
            })

        return results

    # Save FAISS index and original documents
    def save(self, folder="faiss_store"):

        folder = Path(folder)

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        faiss.write_index(
            self.index,
            str(folder / "index.faiss")
        )

        records = [
            {
                "page_content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in self.documents
        ]

        with open(
            folder / "documents.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                records,
                f,
                ensure_ascii=False,
                indent=2
            )

        print("FAISS database saved successfully.")

    # Load existing FAISS database
    @classmethod
    def load(
        cls,
        embedding_manager,
        folder="faiss_store"
    ):

        folder = Path(folder)

        index_path = folder / "index.faiss"
        documents_path = folder / "documents.json"

        if not index_path.exists() or not documents_path.exists():

            raise FileNotFoundError(
                "FAISS database files not found."
            )

        store = cls(embedding_manager)

        store.index = faiss.read_index(
            str(index_path)
        )

        if store.index.d != embedding_manager.dimension:

            raise ValueError(
                "Embedding dimension mismatch."
            )

        with open(
            documents_path,
            "r",
            encoding="utf-8"
        ) as f:

            records = json.load(f)

        store.documents = [
            Document(
                page_content=item["page_content"],
                metadata=item["metadata"]
            )
            for item in records
        ]

        if len(store.documents) != store.index.ntotal:

            raise ValueError(
                "FAISS index and document counts do not match."
            )

        print("FAISS database loaded successfully.")

        return store
