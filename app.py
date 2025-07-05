import streamlit as st
import os
from huggingface_hub import InferenceClient
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN") or st.secrets.get("HF_TOKEN")

# Initialize Inference Client
client = InferenceClient(token=HF_TOKEN)

# Page Configuration
st.set_page_config(page_title="AI Assistant", page_icon="🤖", layout="centered")

st.title("🤖 Open Source AI Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm your AI assistant. How can I help you today?"}
    ]

# Display chat messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant"):
            st.markdown(msg["content"])

# Input at the bottom
user_input = st.chat_input("Type your message and press Enter")

# Only run when user sends a message
if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Show assistant is typing...
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                completion = client.chat_completion(
                    model="meta-llama/Llama-3.1-8B-Instruct",
                    messages=[
                        {"role": msg["role"], "content": msg["content"]}
                        for msg in st.session_state.messages
                    ]
                )
                assistant_response = completion.choices[0].message.content
            except Exception as e:
                assistant_response = f"Error: {e}"

        st.markdown(assistant_response)
    st.session_state.messages.append({"role": "assistant", "content": assistant_response})
