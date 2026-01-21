
!pip install -q transformers sentencepiece accelerate pinecone sentence-transformers

"""setup keys"""

import os

os.environ["PINECONE_API_KEY"] = "pcsk_3bmZoE_49NiUnV7hmhrGwX3AEkMGtoEVPkb26ZRW4jv9gvf9atcqKLGHHrJtqMeHHJxtYE"
os.environ["PINECONE_ENVIRONMENT"] = "us-east-1"

"""initialise pinecone"""

import os
from pinecone import Pinecone, ServerlessSpec

# Initialize Pinecone
pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

INDEX_NAME = "jarvis-index"

# Check if index exists and create if not
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud='aws', region=os.environ["PINECONE_ENVIRONMENT"])
    )

# Connect to the index
index = pc.Index(INDEX_NAME)
print("✅ Pinecone ready")

"""load embedded model"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-large"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

print("✅ Local LLM loaded")

from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("✅ Embedding model loaded")

"""ingest knowledge - vector DB"""

documents = [
    "Jarvis is an enterprise AI assistant for SaaS platforms.",
    "Vector databases enable semantic search and retrieval.",
    "RAG combines retrieval with large language models.",
    "Self-hosted LLMs improve data privacy and security."
]

vectors = []
for i, doc in enumerate(documents):
    embedding = embedder.encode(doc).tolist()
    vectors.append((str(i), embedding, {"text": doc}))

index.upsert(vectors)
print("✅ Knowledge stored in Pinecone")

"""RAG"""

def retrieve_context(query, top_k=2):
    q_emb = embedder.encode(query).tolist()
    res = index.query(
        vector=q_emb,
        top_k=top_k,
        include_metadata=True
    )
    return " ".join([m["metadata"]["text"] for m in res["matches"]])

"""CALL model"""

def ask_llm(prompt):
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    outputs = model.generate(
        **inputs,
        max_new_tokens=200
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

"""jarvis chat function"""

def jarvis(question):
    context = retrieve_context(question)

    prompt = f"""
You are Jarvis, a helpful enterprise AI assistant.

Context:
{context}

Question:
{question}

Answer clearly and concisely:
"""
    return ask_llm(prompt)

"""chat with jarvis"""

while True:
    q = input("🧑 You: ")
    if q.lower() in ["exit", "quit"]:
        break
    print("\n🤖 Jarvis:", jarvis(q), "\n")
