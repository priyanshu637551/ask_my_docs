import streamlit as st
from generator import ask_docs

st.set_page_config(
    page_title="Ask My Docs",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise RAG Assistant")

query = st.text_input(
    "Ask a question about your documents"
)

if st.button("Search") and query:

    with st.spinner("Searching documents..."):
        answer = ask_docs(query)

    st.success("Answer Generated")

    st.markdown("## Response")
    st.write(answer)