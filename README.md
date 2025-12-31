# AI Tutor for Bohr’s Atomic Model (RAG-based)

This project is a **domain-specific AI tutor** that can:
- Answer questions about **Bohr’s Atomic Model**
- Explain concepts in **simple, school-level language**
- Automatically generate **MCQs with answers**

The system uses a **Retrieval-Augmented Generation (RAG)** architecture with a **local instruction-tuned LLM (Phi-3)**.

---

## 🚀 Features

- Semantic search using **FAISS**
- Text embeddings via **SentenceTransformers**
- Local LLM explanations using **Phi-3 (via Ollama)**
- MCQ generation for student assessment
- Fully offline, open-source setup

---

## 🧠 How It Works (Architecture)

User Question
↓
SentenceTransformer (Embeddings)
↓
FAISS Vector Database (Retrieval)
↓
Phi-3 Instruction Model (Explanation + MCQs)

---

## 🛠️ Technologies Used

- Python
- SentenceTransformers
- FAISS
- NumPy
- Phi-3 Mini (local LLM via Ollama)
- Requests

---

## ▶️ How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt

## 🧪 Sample Output

- AI-generated explanation of Bohr’s model
- Automatically generated MCQs with correct answers











## 👤 Author
Rohan Singh