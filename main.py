import chromadb
import ollama
import os
import uuid
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

# For embeddings
from sentence_transformers import SentenceTransformer
from PIL import Image
import io
# For PDF and DOCX parsing
from pypdf import PdfReader
from docx import Document


# --- Configuration ---
# Make sure you have a model running in Ollama, e.g., `ollama run llama3`
OLLAMA_MODEL = "gemma3:4b"
# This model can embed both text and images
EMBEDDING_MODEL = "clip-ViT-B-32"
# Directory to store uploaded images, relative to the backend folder
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- FastAPI App Initialization ---
app = FastAPI(title="Multimodal RAG MVP")

# CORS (Cross-Origin Resource Sharing) middleware to allow frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Allows React dev server
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- ChromaDB & Embedding Model Initialization ---
# Using a persistent, on-disk client to store data between sessions.
CHROMA_PATH = "chroma_db"
client = chromadb.PersistentClient(path=CHROMA_PATH) 

# The collection will store our vectors.
# The 'hnsw:space': 'cosine' is important for CLIP embeddings.
collection = client.get_or_create_collection(
    name="multimodal_rag_collection",
    metadata={"hnsw:space": "cosine"} 
)

# Load the embedding model from sentence-transformers
print("Loading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model loaded.")


# --- Pydantic Models for API Data Validation ---
class QueryRequest(BaseModel):
    query: str

class Source(BaseModel):
    id: str
    type: str # 'text' or 'image'
    content: str # text snippet or image path
    metadata: Optional[dict] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[Source]


# --- Helper Functions ---
def process_and_store_text(content: str, filename: str):
    """Process text content, create embeddings, and store in ChromaDB."""
    # Simple chunking: split by paragraphs
    chunks = [p.strip() for p in content.split('\n\n') if p.strip()]
    if not chunks:
        return

    embeddings = embedding_model.encode(chunks).tolist()
    documents = chunks
    metadatas = [{"type": "text", "source": filename} for _ in chunks]
    ids = [str(uuid.uuid4()) for _ in chunks]

    collection.add(embeddings=embeddings, documents=documents, metadatas=metadatas, ids=ids)
    print(f"Added {len(chunks)} text chunks from {filename} to the collection.")

def process_and_store_image(image_bytes: bytes, filename: str):
    """Process an image, create an embedding, and store it in ChromaDB."""
    image = Image.open(io.BytesIO(image_bytes))
    
    # Store the image on disk
    image_path = os.path.join(UPLOAD_DIR, filename)
    image.save(image_path)

    embedding = embedding_model.encode(image).tolist()
    
    # We store the path to the image as the "document"
    collection.add(
        embeddings=[embedding],
        documents=[f"Image stored at: {image_path}"],
        metadatas=[{"type": "image", "source": filename}],
        ids=[str(uuid.uuid4())]
    )
    print(f"Added image {filename} to the collection.")

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extracts text from a PDF file."""
    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extracts text from a DOCX file."""
    document = Document(io.BytesIO(file_bytes))
    text = ""
    for paragraph in document.paragraphs:
        text += paragraph.text + "\n"
    return text


# --- Installation Note ---
# To use PDF and DOCX support, ensure you have the necessary libraries installed:
# pip install pypdf python-docx
# -------------------------




# --- API Endpoints ---

@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    """
    Endpoint to upload a text or image file.
    It processes the file and stores its embeddings in ChromaDB.
    """
    filename = file.filename
    content_type = file.content_type
    
    try:
        contents = await file.read()
        if content_type == "text/plain":
            process_and_store_text(contents.decode("utf-8"), filename)
            return {"message": f"Text file '{filename}' processed and stored."}
        elif content_type in ["image/png", "image/jpeg", "image/jpg"]:
            process_and_store_image(contents, filename)
            return {"message": f"Image file '{filename}' processed and stored."}
        elif content_type == "application/pdf":
            extracted_text = extract_text_from_pdf(contents)
            process_and_store_text(extracted_text, filename)
            return {"message": f"PDF file '{filename}' processed and stored."}
        elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
            extracted_text = extract_text_from_docx(contents)
            process_and_store_text(extracted_text, filename)
            return {"message": f"DOCX file '{filename}' processed and stored."}
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type. Please upload .txt, .png, .jpg, .pdf, or .docx files.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process file: {str(e)}")


@app.post("/query/", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Endpoint to perform a multimodal query.
    It retrieves relevant context from ChromaDB and generates an answer using Ollama.
    """
    query_text = request.query
    if not query_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # 1. Get query embedding
    query_embedding = embedding_model.encode(query_text).tolist()

    # 2. Retrieve context from ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5 # Retrieve top 5 most relevant results
    )

    if not results or not results['documents'][0]:
        return QueryResponse(answer="I couldn't find any relevant information to answer your question.", sources=[])

    # 3. Format context for the LLM
    context_str = ""
    retrieved_sources = []
    
    documents = results['documents'][0]
    metadatas = results['metadatas'][0]
    ids = results['ids'][0]

    for i, (doc, meta) in enumerate(zip(documents, metadatas)):
        source_type = meta.get('type', 'unknown')
        source_content = ""
        
        if source_type == 'text':
            context_str += f"Source {i+1} (text from {meta.get('source')}):\n{doc}\n\n"
            source_content = doc
        elif source_type == 'image':
            # For images, we pass the file path to the LLM context
            image_path = doc.replace("Image stored at: ", "")
            context_str += f"Source {i+1} (image from {meta.get('source')} at path {image_path}):\nAn image that may be relevant.\n\n"
            source_content = f"/api/images/{os.path.basename(image_path)}" # URL for frontend to fetch image

        retrieved_sources.append(Source(id=ids[i], type=source_type, content=source_content, metadata=meta))

    # 4. Generate answer with Ollama
    prompt = f"""
    You are an intelligent assistant. Use the following context to answer the user's question.
    The context contains text snippets and references to images.
    Provide a concise answer and cite the sources you used by their number (e.g., [1], [2]).

    CONTEXT:
    ---
    {context_str}
    ---
    USER QUESTION: {query_text}

    ANSWER:
    """

    try:
        ollama_response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[{'role': 'user', 'content': prompt}]
        )
        answer = ollama_response['message']['content']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to communicate with Ollama: {str(e)}")

    return QueryResponse(answer=answer, sources=retrieved_sources)

# Add an endpoint to serve the static images
from fastapi.staticfiles import StaticFiles
app.mount("/api/images", StaticFiles(directory=UPLOAD_DIR), name="images")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Multimodal RAG API!"}
