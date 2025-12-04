"""
Streamlit app for Financial LLM with RAG
Simple, clean interface using pre-built models
"""
import sys
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from retriever import get_retriever
from your_model_wrapper import get_model

# Page config
st.set_page_config(
    page_title="Financial LLM Assistant",
    page_icon="💰",
    layout="wide"
)

# CSS
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .answer-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 1rem;
        color: white;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);
        font-size: 1.1rem;
        line-height: 1.8;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'retriever' not in st.session_state:
    st.session_state.retriever = None
if 'model' not in st.session_state:
    st.session_state.model = None

@st.cache_resource
def load_retriever():
    try:
        return get_retriever()
    except Exception as e:
        st.error(f"Error loading retriever: {e}")
        return None

@st.cache_resource
def load_model():
    try:
        return get_model()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# Load models
if st.session_state.retriever is None:
    with st.spinner("Loading retriever..."):
        st.session_state.retriever = load_retriever()

if st.session_state.model is None:
    with st.spinner("Loading model..."):
        st.session_state.model = load_model()

# Title
st.title("💰 Financial LLM Assistant")
st.markdown("Ask questions about finance and get AI-powered answers with RAG")

# Disclaimer
st.info("⚠️ **Disclaimer**: This is an AI-powered assistant for informational purposes only. "
        "Always consult with a qualified financial advisor for investment decisions.")

if st.session_state.retriever is None:
    st.error("Failed to load retriever. Please ensure FAISS index exists at: models/faiss.index")
    st.stop()

model_available = st.session_state.model is not None

# Input
st.header("Ask a Question")
question = st.text_input(
    "Enter your financial question:",
    placeholder="e.g., What is a stock? How does compound interest work?"
)

if st.button("Get Answer", type="primary") or question:
    if question.strip():
        # Retrieve
        with st.spinner("Retrieving relevant documents..."):
            retrieved_docs = st.session_state.retriever.retrieve(question, top_k=3)
        
        # Show retrieved docs
        st.header("📚 Source Documents")
        for i, doc in enumerate(retrieved_docs, 1):
            with st.expander(f"Document {i} (Relevance: {doc['score']:.2%})"):
                st.write(doc["content"][:500] + "..." if len(doc["content"]) > 500 else doc["content"])
        
        # Generate answer
        if model_available:
            st.header("💡 Answer")
            with st.spinner("Generating answer..."):
                try:
                    # Create a focused prompt that only answers the specific question
                    context_text = "\n".join([f"{doc['content'][:300]}" for doc in retrieved_docs])
                    
                    prompt = f"""<|system|>
You are a financial expert. Answer the question concisely and accurately based on the reference information provided. Only answer the specific question asked. Do not include multiple questions or answers.
<|user|>
Reference Information:
{context_text}

Question: {question}
<|assistant|>
"""
                    
                    start_time = time.time()
                    # Reduced to 80 tokens for faster generation (2-3 sentences)
                    answer = st.session_state.model.generate_answer(prompt, max_new_tokens=80, temperature=0.5)
                    gen_time = time.time() - start_time
                    
                    # Clean answer - remove multiple questions if present
                    if "Question:" in answer:
                        answer = answer.split("Question:")[0].strip()
                    if "\n\n" in answer:
                        # Take first paragraph only
                        answer = answer.split("\n\n")[0].strip()
                    
                    st.markdown(f'<div class="answer-box">{answer}</div>', unsafe_allow_html=True)
                    
                    # Metrics
                    col1, col2 = st.columns(2)
                    col1.metric("Generation Time", f"{gen_time:.2f}s")
                    col2.metric("Documents Retrieved", len(retrieved_docs))
                    
                except Exception as e:
                    st.error(f"Error: {e}")
        else:
            st.header("Retrieved Information")
            st.info("Model not available. Here are the most relevant documents:")
            for i, doc in enumerate(retrieved_docs, 1):
                st.markdown(f"**Document {i}**")
                st.write(doc["content"])
    else:
        st.info("Please enter a question")

# Footer
st.markdown("---")
st.markdown("Built with TinyLlama + LoRA + FAISS RAG | Pre-built Models")

