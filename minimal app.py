import os
import streamlit as st
from openai import OpenAI

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "your_folder_id_here")
API_KEY = os.getenv("YANDEX_API_KEY", "your_api_key_here")

MODEL_NAME = "deepseek-v4-flash/latest" # "yandexgpt-5-pro" # os.getenv("MODEL_NAME", "model_name")
MODEL_URI = f"gpt://{FOLDER_ID}/{MODEL_NAME}" # os.getenv("MODEL_URI", "your_model_uri_here") # f"gpt://{FOLDER_ID}/{MODEL_NAME}"

client = OpenAI(
    api_key=API_KEY,
    project=FOLDER_ID,  
    base_url="https://ai.api.cloud.yandex.net/v1"
)

st.set_page_config(page_title="Sweet Plasma Chat", page_icon="🤖")
st.title("Sweet Plasma Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything about Yandex AI Studio..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            stream = client.chat.completions.create(
                model=MODEL_URI,
                messages=[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ],
                stream=True,
                temperature=0.7,
            )
            
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
        except Exception as e:
            full_response = f"An error occurred: {str(e)}"
            message_placeholder.error(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
