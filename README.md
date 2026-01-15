

https://github.com/user-attachments/assets/331e725f-8a0a-4afd-a916-ea27db35d4e6

# RAG‑based AI Chatbot 

---

## 📌 Overview

This project builds a **complete RAG pipeline** that answers questions using information retrieved from a PDF document. It demonstrates how real-world RAG systems work by combining document retrieval with LLM-based answer generation.

The goal is to understand the **core internals of RAG pipelines**, including ingestion, embeddings, retrieval, and generation.

---

## 🧠 What is RAG?

Retrieval-Augmented Generation (RAG) improves LLM responses by:

* Retrieving relevant context from external documents
* Injecting that context into the prompt
* Generating accurate, grounded answers

---

## 🎯 Project Flow

* Load PDF using **PyPDFLoader**
* Split text into chunks using **RecursiveCharacterTextSplitter**
* Generate embeddings with **OpenAI embeddings**
* Store embeddings in **FAISS**
* Retrieve relevant chunks for a user query
* Generate final answer using an **OpenAI GPT model**
* Orchestrate the flow using **LangGraph**

---

## 🖥️ Interfaces

* **Streamlit UI** for interactive Q&A
* **FastAPI endpoint** for API access

Each response returns:

* Final answer
* Retrieved context chunks


