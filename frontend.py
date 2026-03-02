import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Demo", layout="wide")

st.title("📄 Document Q&A (RAG System)")

# ----------------------
# File Upload Section
# ----------------------
st.header("Upload Document")

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file is not None:
    files = {"file": uploaded_file.getvalue()}
    response = requests.post(f"{API_URL}/upload", files={"file": uploaded_file})
    
    if response.status_code == 200:
        st.success("Document uploaded successfully!")
    else:
        st.error("Upload failed.")

# ----------------------
# Chat Section
# ----------------------
st.header("Ask Questions")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

question = st.text_input("Enter your question:")

if st.button("Ask"):
    if question:
        with st.spinner("Thinking... 🤖"):
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": question}
            )

        if response.status_code == 200:
            data = response.json()

            st.session_state.chat_history.append(
                {
                    "question": question,
                    "answer": data["answer"],
                    "sources": data.get("sources", [])
                }
            )
        else:
            st.error("Error getting answer.")

# ----------------------
# Display Chat
# ----------------------
for chat in st.session_state.chat_history:
    st.markdown(f"**You:** {chat['question']}")
    st.markdown(f"**Answer:** {chat['answer']}")
    
    if chat["sources"]:
        with st.expander("View Sources"):
            for src in chat["sources"]:
                st.write(src)