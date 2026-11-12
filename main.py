import pymupdf
import json
import re
import html

from io import BytesIO
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL
from typing import List

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from qdrant_client import QdrantClient, models



def extract_pdf_text(file_bytes, filename):

    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    pages = []

    try:
        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as document:

            if document.needs_pass:
                raise ValueError("PDF is password protected.")

            total_pages = len(document)

            for page_number, page in enumerate(document, start=1):

                text = page.get_text("text", sort=True)

                if not text.strip():
                    continue

                pages.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "source_type": "uploaded_pdf",
                            "page_number": page_number,
                            "total_pages": total_pages,
                            "title": document.metadata.get("title")
                                     or Path(filename).stem
                        }
                    )
                )

    except pymupdf.FileDataError as e:
        raise ValueError("Invalid or corrupted PDF file.") from e

    if not pages:
        raise ValueError(
            "No extractable text found. OCR may be required."
        )

    return pages


def document_generator(file_bytes, filename, limit=None):

    if not file_bytes:
        raise ValueError("Uploaded dataset is empty.")

    if limit is not None and limit < 0:
        raise ValueError("Limit cannot be negative.")

    count = 0

    with BytesIO(file_bytes) as f:

        for line_number, line in enumerate(f, start=1):

            if limit is not None and count >= limit:
                break

            if not line.strip():
                continue

            try:
                paper = json.loads(line.decode("utf-8-sig"))

            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from e

            if not isinstance(paper, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}"
                )

            # Extract paper information
            title = " ".join(
                str(paper.get("title") or "").split()
            )

            abstract = " ".join(
                str(paper.get("abstract") or "").split()
            )

            category = str(
                paper.get("categories") or ""
            ).strip()

            results = " ".join(
                str(paper.get("results") or "").split()
            )

            if not title or not abstract:
                continue

            # Combine document content
            text_parts = []

            if category:
                text_parts.append(f"Category: {category}")

            text_parts.extend([
                f"Title: {title}",
                f"Abstract: {abstract}"
            ])

            if results:
                text_parts.append(f"Results: {results}")

            text = "\n\n".join(text_parts)

            yield Document(
                page_content=text,
                metadata={
                    "id": str(paper.get("id") or ""),
                    "title": title,
                    "category": category,
                    "has_results": bool(results),
                    "source": filename,
                    "source_type": "jsonl_upload",
                    "line_number": line_number
                }
            )

            count += 1

def text_preprocessing(text):

    # Convert HTML entities
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"</?[a-zA-Z][^>]*>", " ", text)

    # Remove unwanted characters
    text = text.replace("\x00", "")
    text = text.replace("\u00ad", "")

    # Fix words split across lines
    text = re.sub(r"-\s*\n\s*(?=\w)", "", text)

    # Normalize spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Replace single line breaks with spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

    # Normalize multiple blank lines
    text = re.sub(r"\n{2,}", "\n\n", text)

    return text.strip()


def clean_documents(documents):

    cleaned_documents = []

    for doc in documents:

        cleaned_text = text_preprocessing(
            doc.page_content
        )

        if not cleaned_text:
            continue

        cleaned_documents.append(
            Document(
                page_content=cleaned_text,
                metadata=dict(doc.metadata)
            )
        )

    return cleaned_documents

def split_batch(
    batch,
    chunk_size=1000,
    chunk_overlap=200
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Invalid chunk overlap.")

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,

        length_function=len,

        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ],

        add_start_index=True
    )

    split_docs = text_splitter.split_documents(batch)

    for doc in split_docs:

        metadata = doc.metadata

        # Assign a consistent paper ID
        paper_id = (
            metadata.get("paper_id")
            or metadata.get("id")
            or metadata.get("title")
            or metadata.get("line_number")
            or metadata.get("source")
            or "unknown"
        )

        metadata["paper_id"] = str(paper_id)

        # Generate chunk identifier
        page = metadata.get("page_number", "na")
        start = metadata.get("start_index", 0)

        metadata["chunk_id"] = f"{page}:{start}"

    return split_docs

def document_batch_generator(generator, batch_size=64):
    batch = []

    for doc in generator:
        batch.append(doc)

        if len(batch) == batch_size:
            yield batch   # return batch
            batch = []

    # last remaining docs
    if batch:
        yield batch



class EmbeddingManager:

    def __init__(
        self,
        model_url="https://tfhub.dev/google/universal-sentence-encoder/4",
        batch_size=16,
        device="/CPU:0"
    ):
        self.model_url = model_url
        self.batch_size = batch_size
        self.device = device
        self.model = None
        self.embedding_dimension = None

        self._load_model()

    def _load_model(self):
        try:
            print("Loading Universal Sentence Encoder...")

            with tf.device(self.device):
                self.model = hub.load(self.model_url)
                sample = self.model(tf.constant(["test sentence"]))

            self.embedding_dimension = int(sample.shape[-1])

            print("Model loaded successfully!")
            print("Embedding Dimension:", self.embedding_dimension)
            print("Execution Device:", self.device)

        except Exception as e:
            print("Error loading embedding model:", e)
            raise

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:

        if self.model is None:
            raise ValueError("Embedding model is not loaded.")

        if isinstance(texts, str):
            raise TypeError("Expected a list of texts.")

        texts = [str(text).strip() for text in texts]

        if not texts:
            return np.empty(
                (0, self.embedding_dimension),
                dtype=np.float32
            )

        if any(not text for text in texts):
            raise ValueError("Input contains empty text.")

        print(f"Generating embeddings for {len(texts)} texts...")

        embeddings = []

        for i in range(0, len(texts), self.batch_size):

            batch = texts[i:i + self.batch_size]

            with tf.device(self.device):
                batch_embeddings = self.model(tf.constant(batch))

                batch_embeddings = tf.math.l2_normalize(
                    batch_embeddings,
                    axis=1
                )

            embeddings.append(
                batch_embeddings.numpy().astype(np.float32)
            )

        embeddings = np.vstack(embeddings)

        print("Generated embeddings successfully!")
        print("Embedding Shape:", embeddings.shape)

        return embeddings

    # Generate embedding for a single query
    def generate_query_embedding(self, query: str):

        return self.generate_embeddings([query])[0]

class QdrantVectorStore:

    def __init__(
        self,
        embedding_manager,
        collection_name="research_papers",
        vector_size=None,
        path="vector_db/qdrant"
    ):

        self.embedding_manager = embedding_manager
        self.collection_name = collection_name
        self.vector_size = (
            vector_size or embedding_manager.embedding_dimension
        )

        # Initialize persistent Qdrant client
        self.client = QdrantClient(
            path=path
        )

        self._create_collection()

    # Create Qdrant collection
    def _create_collection(self):

        if not self.client.collection_exists(
            self.collection_name
        ):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE
                )
            )

            print("Qdrant collection created successfully!")

        else:
            print("Qdrant collection already exists!")

    # Generate unique point ID
    def _generate_point_id(self, document):

        metadata = document.metadata

        source = str(metadata.get("source", "unknown"))

        paper_id = str(
            metadata.get("paper_id")
            or metadata.get("id")
            or metadata.get("title")
            or metadata.get("line_number")
            or source
        )

        chunk_id = metadata.get("chunk_id")

        if chunk_id is None:
            raise ValueError("Missing chunk_id in document metadata.")

        unique_key = f"{source}|{paper_id}|{chunk_id}"

        return str(
            uuid5(NAMESPACE_URL, unique_key)
        )

    # Add documents to Qdrant
    def add_documents(self, documents, batch_size=16):

        if not documents:
            return 0

        total_stored = 0

        for start in range(0, len(documents), batch_size):

            batch = documents[start:start + batch_size]

            texts = [
                doc.page_content for doc in batch
            ]

            # Generate embeddings
            embeddings = self.embedding_manager.generate_embeddings(
                texts
            )

            points = []

            for doc, embedding in zip(batch, embeddings):

                payload = dict(doc.metadata)

                # Ensure paper_id exists in Qdrant payload
                payload["paper_id"] = str(
                    payload.get("paper_id")
                    or payload.get("id")
                    or payload.get("title")
                    or payload.get("line_number")
                    or payload.get("source")
                    or "unknown"
                )

                # Store original chunk text
                payload["text"] = doc.page_content

                point = models.PointStruct(

                    id=self._generate_point_id(doc),

                    vector=embedding.tolist(),

                    payload=json.loads(
                        json.dumps(payload, default=str)
                    )
                )

                points.append(point)

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )

            total_stored += len(points)

        print(f"Successfully stored {total_stored} chunks.")

        return total_stored

    # Search for relevant documents
    def similarity_search(
        self,
        query,
        top_k=5,
        paper_id=None,
        source=None
    ):

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        # Generate query embedding
        query_embedding = (
            self.embedding_manager.generate_query_embedding(query)
        )

        # Apply metadata filters when provided
        conditions = []

        if paper_id is not None:
            conditions.append(
                models.FieldCondition(
                    key="paper_id",
                    match=models.MatchValue(value=paper_id)
                )
            )

        if source is not None:
            conditions.append(
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source)
                )
            )

        query_filter = (
            models.Filter(must=conditions)
            if conditions else None
        )

        # Search Qdrant
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True
        )

        retrieved_documents = []

        for result in response.points:

            payload = dict(result.payload or {})

            text = payload.pop("text", "")

            document = Document(
                page_content=text,
                metadata=payload
            )

            retrieved_documents.append(
                (document, result.score)
            )

        return retrieved_documents

    # Delete documents belonging to a particular source
    def delete_by_source(self, source):

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="source",
                            match=models.MatchValue(value=source)
                        )
                    ]
                )
            ),
            wait=True
        )

        print(f"Documents deleted for source: {source}")

    # Get total stored points
    def count_documents(self):

        result = self.client.count(
            collection_name=self.collection_name,
            exact=True
        )

        return result.count 

    def generate_query_embedding(self, query: str) -> np.ndarray:

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        embedding = self.generate_embeddings([query])

        return embedding[0]


# ==================== Original notebook cell 9 ====================
def ingest_documents(
    document_generator,
    vector_store,
    batch_size=64
):

    total_stored = 0

    for batch in document_batch_generator(
        document_generator,
        batch_size
    ):

        # Step 1: Clean documents
        cleaned_docs = clean_documents(batch)

        if not cleaned_docs:
            continue

        # Step 2: Split documents into chunks
        chunks = split_batch(
            cleaned_docs,
            chunk_size=1000,
            chunk_overlap=200
        )

        # Step 3: Generate embeddings and store in Qdrant
        stored = vector_store.add_documents(chunks)

        total_stored += stored