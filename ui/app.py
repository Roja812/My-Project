import streamlit as st
import sys
import os

# Adjust path to import src
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.processing.text_chunker import TextChunker
from src.storage.vector_store import VectorStore
from src.embeddings.embedding_manager import EmbeddingManager
from src.retrieval.search_engine import SearchEngine
from src.intelligence.llm_client import LLMClient
from src.intelligence.answer_generator import AnswerGenerator

# Page Config
st.set_page_config(page_title="Academic Intelligence System", layout="wide")

# Session State Initialization
if "system_initialized" not in st.session_state:
    st.session_state.system_initialized = False
    
def init_system():
    with st.spinner("Initializing AI Components..."):
        try:
            st.session_state.chunker = TextChunker()
            st.session_state.vector_store = VectorStore()
            st.session_state.embedding_manager = EmbeddingManager()
            st.session_state.search_engine = SearchEngine(st.session_state.vector_store, st.session_state.embedding_manager)
            st.session_state.llm_client = LLMClient()
            st.session_state.answer_generator = AnswerGenerator(st.session_state.llm_client)
            st.session_state.system_initialized = True
            st.success("System Initialized!")
        except Exception as e:
            st.error(f"Initialization Failed: {e}")

st.title("🎓 Academic Intelligence System")
st.markdown("Context-aware question answering for academic notes.")

# Sidebar
with st.sidebar:
    st.header("Setup")
    if not st.session_state.system_initialized:
        if st.button("Initialize System"):
            init_system()
    else:
        st.success("System Active")
        
    st.divider()
    
    st.subheader("Load Notes")
    text_input = st.text_area("Paste Academic Text Here", height=200)
    uploaded_file = st.file_uploader("Or Upload .txt", type=["txt"])
    
    if st.button("Process & Index", type="primary"):
        if not st.session_state.system_initialized:
            st.error("Please initialize the system first.")
        else:
            text_to_process = ""
            try:
                if uploaded_file:
                    # Try utf-8 first, then latin-1
                    bytes_data = uploaded_file.getvalue()
                    try:
                        text_to_process = bytes_data.decode("utf-8")
                    except UnicodeDecodeError:
                        text_to_process = bytes_data.decode("latin-1")
                        st.warning("File decoded using latin-1 fallback.")
                elif text_input:
                    text_to_process = text_input
                    
                if text_to_process:
                    with st.spinner("Chunking & Indexing..."):
                        # 1. Chunk
                        chunks = st.session_state.chunker.chunk(text_to_process)
                        if not chunks:
                            st.error("No chunks created. Text might be too short or empty.")
                        else:
                            chunk_texts = [c["text"] for c in chunks]
                            
                            # 2. Embed
                            embeddings = st.session_state.embedding_manager.embed_texts(chunk_texts)
                            
                            # 3. Store
                            st.session_state.vector_store.clear()
                            st.session_state.vector_store.add_documents(chunks, embeddings)
                            
                            st.success(f"✅ Successfully Indexed {len(chunks)} chunks!")
                            st.session_state.indexed = True
                else:
                    st.warning("Please provide text.")
            except Exception as e:
                st.error(f"Error processing text: {e}")

    # Status Display
    if hasattr(st.session_state, 'vector_store') and st.session_state.vector_store.chunks:
        st.info(f"📚 Knowledge Base: {len(st.session_state.vector_store.chunks)} chunks ready.")
    else:
        st.caption("Knowledge base is empty.")

# Main Component
if st.session_state.system_initialized:
    query = st.text_input("Ask a question about the notes:")
    
    if query:
        with st.spinner("Analyzing..."):
            # 1. Search
            results = st.session_state.search_engine.search(query)
            
            # 2. Generate
            if results:
                context_chunks = results
                answer = st.session_state.answer_generator.generate_answer(query, context_chunks)
                
                st.markdown("### Answer")
                st.write(answer)
                
                with st.expander("View Sources"):
                    for i, res in enumerate(results):
                        st.markdown(f"**Source {i+1} (Score: {res['score']:.2f})**")
                        st.text(res['chunk']['text'])
            else:
                st.warning("No relevant information found.")
