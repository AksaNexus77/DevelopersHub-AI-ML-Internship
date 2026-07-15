"""streamlit_app.py

Streamlit UI for the Health Query Chatbot.

Run locally:
    streamlit run src/streamlit_app.py

This UI preserves full chat history and routes every user message through
HealthChatbot.ask(), including deterministic keyword safety checks.
"""

from __future__ import annotations

import base64
import streamlit as st

import os
import sys

# Ensure project root is on sys.path when running via `streamlit run src/streamlit_app.py`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.chatbot import HealthChatbot



st.set_page_config(
    page_title="Health Query Chatbot (Task 4)",
    page_icon="🩺",
    layout="centered",
)


def _get_bot() -> HealthChatbot:
    if "bot" not in st.session_state:
        st.session_state.bot = HealthChatbot(keep_history=True)
    return st.session_state.bot


def _init_messages() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def main() -> None:
    st.title("🩺 Health Query Chatbot")
    st.caption("General health information with deterministic safety filters (Task 4).")

    bot = _get_bot()
    _init_messages()

    with st.sidebar:
        st.markdown("**Backend**")
        st.write(getattr(bot, "backend", None).name if getattr(bot, "backend", None) else "Unknown")
        st.markdown("---")
        st.markdown("**Image (optional)**")
        uploaded_file = st.file_uploader("Upload an image...", type=["png", "jpg", "jpeg"])
        image_data = None
        image_mime = "image/png"
        if uploaded_file is not None:
            bytes_data = uploaded_file.read()
            image_data = base64.b64encode(bytes_data).decode("utf-8")
            image_mime = uploaded_file.type or "image/png"
            st.image(uploaded_file, caption="Uploaded image", use_column_width=True)
        st.markdown("---")
        if st.button("Clear chat", type="primary"):
            st.session_state.messages = []
            bot.history = []
            st.rerun()

    # Render existing chat
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.chat_message("user").write(msg["content"])
        else:
            st.chat_message("assistant").write(msg["content"])

    user_text = st.chat_input("Ask a general health question...")
    if not user_text:
        return

    st.chat_message("user").write(user_text)
    st.session_state.messages.append({"role": "user", "content": user_text})

    with st.chat_message("assistant"):
        response = bot.ask(user_text, image_data=image_data, image_mime=image_mime)
        st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()

