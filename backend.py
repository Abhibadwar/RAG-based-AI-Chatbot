from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
import os
# --------------------
# Load
# --------------------
load_dotenv()


# --------------------
# LLM
# --------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)



# --------------------
# Load PDF
# --------------------
loader = PyPDFLoader("data/Ebook-Agentic-AI.pdf")
docs = loader.load()


# --------------------
# Split text
# --------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n"]
)

recursive_chunks = text_splitter.create_documents(
    [d.page_content for d in docs]
)


# --------------------
# Embeddings
# --------------------
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# --------------------
# Vector Store
# --------------------
vectorstore = FAISS.from_documents(recursive_chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})



# --------------------
# LangGraph State
# --------------------
class RAGState(TypedDict):
    question: str
    context: List[str]
    answer: str


# --------------------
# Nodes
# --------------------
def retrieve_node(state: RAGState):
    docs = retriever.invoke(state["question"])
    return {"context": [doc.page_content for doc in docs]}

def generate_node(state: RAGState):
    context = "\n\n".join(state["context"])

    prompt = f"""
Use ONLY the context below to answer.
If the answer is not present, say "I don't know".

Question:
{state['question']}

Context:
{context}
"""

    result = llm.invoke(prompt)
    
    return {
        "answer": result.content}



# --------------------
# Graph
# --------------------
graph = StateGraph(RAGState)

graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)

graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

app = graph.compile()


# --------------------
# Public function
# --------------------
def agentic_rag(question: str):
    return app.invoke({"question": question})
