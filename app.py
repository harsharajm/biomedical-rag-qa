"""Step 5: a small web demo.

Run:  streamlit run app.py
"""
import streamlit as st

from rag import LLMUnavailable, generate_answer, load_retrievers

st.set_page_config(page_title="Biomedical Literature Q&A", layout="wide")
st.title("Biomedical Literature Q&A")
st.caption("Answers questions from 28,000 PubMed abstracts, citing its sources.")


@st.cache_resource  # load the index and models once, not on every click
def get_retrievers():
    return load_retrievers()


retrievers, id_to_text = get_retrievers()

question = st.text_input("Question", "Is the protein Papilin secreted?")
col1, col2 = st.columns(2)
method = col1.selectbox("Retriever", list(retrievers), index=2)
k = col2.slider("Passages to retrieve", 1, 10, 5)

if st.button("Ask") and question:
    ids = retrievers[method].search(question, k=k)
    passages = [(pid, id_to_text[pid]) for pid in ids]

    st.subheader("Answer")
    try:
        with st.spinner("Generating answer ..."):
            st.write(generate_answer(question, passages))
    except LLMUnavailable as e:
        st.warning(f"{e} Showing the retrieved passages only.")

    st.subheader("Sources")
    for n, (pid, text) in enumerate(passages, start=1):
        with st.expander(f"[{n}] PubMed {pid}"):
            st.write(text)
