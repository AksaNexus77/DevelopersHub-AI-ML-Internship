"""
app.py

Streamlit web interface for the Mental Health Support Chatbot.

Usage:
    streamlit run src/app.py

Author: DevelopersHub AI/ML Engineering Internship - Task 5
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from src.chatbot import MentalHealthChatbot

st.set_page_config(page_title="Mental Health Support Chatbot", page_icon="🌿")

st.title("🌿 Mental Health Support Chatbot")
st.caption(
    "A supportive listener for everyday stress, anxiety, and emotional "
    "wellness. **This is not a crisis service or a substitute for "
    "therapy** — if you're in crisis, please see the resources in the "
    "sidebar."
)

with st.sidebar:
    st.header("If you're in crisis")
    st.markdown(
        "- **Pakistan — Umang:** 0311-7786264 (24/7)\n"
        "- **Pakistan — Rozan:** 0800-22444\n"
        "- **US/Canada — 988:** call or text 988\n"
        "- **UK — Samaritans:** 116 123\n"
        "- **Elsewhere:** [findahelpline.com](https://findahelpline.com)\n\n"
        "In immediate danger? Call your local emergency number "
        "(Pakistan: 15 / 1122, US/Canada: 911)."
    )
    st.divider()
    if st.button("Clear conversation"):
        st.session_state.pop("chatbot", None)
        st.session_state.pop("messages", None)
        st.rerun()

if "chatbot" not in st.session_state:
    st.session_state.chatbot = MentalHealthChatbot()
    st.session_state.messages = []

st.markdown("---")
with st.expander("Session info", expanded=False):
    st.write({"backend": st.session_state.chatbot.backend.name, "messages": len(st.session_state.messages)})

st.caption(f"Backend: {st.session_state.chatbot.backend.name}")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("How are you feeling today?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        response = st.session_state.chatbot.ask(prompt)
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
