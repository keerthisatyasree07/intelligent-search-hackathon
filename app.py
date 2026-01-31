import streamlit as st
from search import llm_answer

st.set_page_config(page_title="Intelligent Research Search")
st.title("🔍 Search across 24,000+ research papers")

query = st.text_input("Enter complex research query:")

if st.button("Search"):
    with st.spinner("Analyzing papers..."):
        answer = llm_answer(query)
        st.markdown(answer)
