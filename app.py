import streamlit as st
import os
import tempfile
from rag_utils import load_pdf, split_text, create_vector_store, get_relevant_docs

st.set_page_config(page_title="PDF Semantic Search", layout="wide")

st.title("🔍 Semantic Search in PDF")
st.markdown("Upload a book and search for relevant passages using **Cosine Similarity**.")

# Sidebar for File Upload
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")

if uploaded_file is not None:
    # Save uploaded file to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    st.success("File uploaded successfully!")

    if "vector_store" not in st.session_state:
        if st.button("Process Document"):
            with st.spinner("Processing document and creating embeddings..."):
                try:
                    # 1. Load PDF
                    documents = load_pdf(tmp_file_path)
                    
                    # 2. Split Text
                    texts = split_text(documents)
                    
                    # 3. Create Vector Store
                    st.session_state.vector_store = create_vector_store(texts)
                    
                    st.success("Document processed! You can now search.")
                except Exception as e:
                    st.error(f"Error processing document: {e}")
                finally:
                    # Clean up temp file
                    if os.path.exists(tmp_file_path):
                        os.remove(tmp_file_path)
    else:
        st.info("Document is processed and ready for search.")

# Search Interface
query = st.text_input("Enter your search query:")

if query:
    if "vector_store" not in st.session_state:
        st.error("Please upload and process a document first.")
    else:
        with st.spinner("Searching..."):
            try:
                results = get_relevant_docs(st.session_state.vector_store, query)
                
                st.subheader("Top Search Results")
                for i, doc in enumerate(results):
                    with st.expander(f"Result {i+1}", expanded=True):
                        st.markdown(doc.page_content)
                        st.caption(f"Source: Page {doc.metadata.get('page', 'Unknown')}")
            except Exception as e:
                st.error(f"Error searching: {e}")
