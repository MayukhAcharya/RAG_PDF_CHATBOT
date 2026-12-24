import itertools
import hashlib
from pathlib import Path

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from src.pdfChatbot import createFinalFlow
from src.utils.validatePdf import validate_pdf

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="PDF Chatbot", page_icon="📄")
st.title("📄 Chat with your PDF")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_path" not in st.session_state:
    st.session_state.pdf_path = None
    st.session_state.pdf_name = None

with st.sidebar:
    st.header("Options")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is not None:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        path = UPLOAD_DIR / f"{digest}.pdf"

        # validate only when it's a different file
        if st.session_state.pdf_path != str(path):
            error = validate_pdf(data)
            if error:
                st.error(error)
                # disable chat so the previous PDF isn't queried by mistake
                st.session_state.pdf_path = None
                st.session_state.pdf_name = None
                st.session_state.messages = []
            else:
                if not path.exists():
                    path.write_bytes(data)
                st.session_state.pdf_path = str(path)
                st.session_state.pdf_name = uploaded.name
                st.session_state.messages = []

    if st.session_state.pdf_name:
        st.caption(f"Active PDF: {st.session_state.pdf_name}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

if st.session_state.pdf_path is None:
    st.info("Upload a PDF in the sidebar to get started.")

if userQuery := st.chat_input(
    "Ask a question about the PDF...", disabled=st.session_state.pdf_path is None
):
    history = list(st.session_state.messages)
    st.session_state.messages.append(HumanMessage(userQuery))
    with st.chat_message("user"):
        st.markdown(userQuery)

    with st.chat_message("assistant"):
        try:
            # the marker file records that this PDF was indexed before
            marker = Path(st.session_state.pdf_path).with_suffix(".indexed")
            spinner_text = (
                "Thinking..."
                if marker.exists()
                else "Indexing PDF (first question only) and thinking..."
            )

            with st.spinner(spinner_text):
                stream = createFinalFlow(userQuery, history, st.session_state.pdf_path)
                first = next(
                    stream, None
                )  # indexing (if needed) + retrieval + LLM startup

            marker.touch()  # got this far, so indexing succeeded

            chunks = itertools.chain([first] if first is not None else [], stream)
            answer = st.write_stream(chunks)
        except Exception as e:
            answer = f"Sorry, something went wrong: `{e}`"
            st.markdown(answer)

    st.session_state.messages.append(AIMessage(answer))
