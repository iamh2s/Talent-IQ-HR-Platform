import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import os
from dotenv import load_dotenv
load_dotenv()
def render_hr_chatbot():

    st.markdown("""
        <style>
        .main {
            background-color: #f5f7f9;
        }
        .title-header {
            font-size: 3em;
            font-weight: bold;
        }
        </style>
        """, unsafe_allow_html=True)

    @st.cache_resource
    def get_llm():
        return ChatGroq(
            model_name="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY")
)

    llm = get_llm()
    
    st.title("T-IQ HR Oracle")
    st.write("AI-Powered Talent Intelligence Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if st.button("Clear Chat History"):
      st.session_state.messages = []
        
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    if prompt := st.chat_input("Ask HR questions..."):

        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):

            system_prompt = """You are T-IQ HR Oracle, a professional HR assistant.
            Provide clear HR insights and recommendations."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt)
            ]

            response = llm.invoke(messages).content

            st.markdown(response)

            st.session_state.messages.append(
                {"role": "assistant", "content": response}
            )

           