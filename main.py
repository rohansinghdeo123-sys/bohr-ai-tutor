import requests

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Step 1: Read Bohr's Model notes
with open("bohr_model.txt", "r", encoding="utf-8") as file:
    topic_text = file.read()

print("Bohr's Model Notes:\n")
print(topic_text)

# Step 2: Break the topic text into chunks
def chunk_text(text):
    paragraphs = text.split("\n\n")   # split by empty line
    chunks = []

    for para in paragraphs:
        clean_para = para.strip()
        if clean_para:
            chunks.append(clean_para)

    return chunks

chunks = chunk_text(topic_text)

print("\n---- CHUNKS CREATED ----\n")
for i, chunk in enumerate(chunks, start=1):
    print(f"Chunk {i}:")
    print(chunk)
    print("-" * 40)

# Step 3: Create embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embedding_model.encode(
    chunks,
    normalize_embeddings=True
)

print("\nEmbeddings created.")
print("Embedding size:", chunk_embeddings.shape)

# Step 4: Store embeddings in FAISS
embedding_dimension = chunk_embeddings.shape[1]

index = faiss.IndexFlatL2(embedding_dimension)
index.add(np.array(chunk_embeddings))

print("\n---- FAISS INDEX CREATED ----")
print("Number of vectors stored in FAISS:", index.ntotal)

# Step 5: Ask a question and retrieve relevant chunk

user_question = "Why do electrons not lose energy in Bohr's model?"

# Convert question to embedding
question_embedding = embedding_model.encode(
    [user_question],
    normalize_embeddings=True
)

# Search FAISS (k=1 means best match)
distances, indices = index.search(
    np.array(question_embedding),
    k=3
)

print("\n---- USER QUESTION ----")
print(user_question)

print("\n---- TOP MATCHING CHUNKS ----")
for rank, idx in enumerate(indices[0], start=1):
    print(f"\nResult {rank}:")
    print(chunks[idx])


# Collect top chunks from FAISS results
top_chunks = [chunks[idx] for idx in indices[0]]


# Step 7: Explain using Phi-3 (local LLM via Ollama)
def explain_with_phi3(question, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
Explain the answer in simple, scientifically accurate language
appropriate for a school student.

Use ONLY the information given below.
Do not add extra facts.

Question:
{question}

Content:
{context}

Explanation:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

final_answer = explain_with_phi3(user_question, top_chunks)

print("\n---- FINAL EXPLANATION (PHI-3 AI TUTOR) ----\n")
print(final_answer)

# Step 8: Generate MCQs using Phi-3

def generate_mcqs(context_chunks, num_questions=3):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a chemistry teacher.

Based ONLY on the content below, generate {num_questions} multiple-choice questions (MCQs)
suitable for a school student.

Rules:
- Each question must have 4 options (A, B, C, D)
- Clearly mention the correct answer
- Do not add any information not present in the content

Content:
{context}

Format:
Q1. Question text
A. option
B. option
C. option
D. option
Answer: X
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi3",
            "prompt": prompt,
            "stream": False
        }
    )

    return response.json()["response"]

mcqs = generate_mcqs(top_chunks, num_questions=3)

print("\n---- MCQs (AI GENERATED) ----\n")
print(mcqs)

