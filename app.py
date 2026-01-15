import streamlit as st
from backend import agentic_rag

st.title("Agentic AI RAG")

# -------------------------
# Session State
# -------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -------------------------
# Input
# -------------------------
question = st.text_input("Ask a question from the PDF:")

if st.button("Ask") and question:
    result = agentic_rag(question)

    st.session_state.history.append({
        "question": question,
        "answer": result["answer"]
    })

# -------------------------
# Display
# -------------------------
for item in reversed(st.session_state.history):
    st.write("Question:", item["question"])
    st.write("Answer:", item["answer"])
 
