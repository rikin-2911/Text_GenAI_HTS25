import streamlit as st
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import (
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    AIMessagePromptTemplate,
    ChatPromptTemplate
)

# Custom CSS for improved UI
st.markdown("""
    <style>
        /* General layout */
        .main {
            background-color: #0f0f0f;
            color: #ffffff;
            font-family: 'Arial', sans-serif;
        }
        
        /* Sidebar customization */
        .sidebar .sidebar-content {
            background-color: #1f1f1f;
            color: #ffffff;
        }
        
        .sidebar .sidebar-content h2 {
            color: #61dafb;
        }
        
        /* Chat message styling */
        .user-bubble {
            background-color: #2d7d9a;
            color: white;
            border-radius: 10px;
            padding: 10px;
            margin: 5px 0;
            text-align: right;
            width: 60%;
            float: right;
            clear: both;
        }
        
        .ai-bubble {
            background-color: #444444;
            color: white;
            border-radius: 10px;
            padding: 10px;
            margin: 5px 0;
            text-align: left;
            width: 60%;
            float: left;
            clear: both;
        }
        
        /* Input and select box styling */
        .stTextInput textarea {
            color: #ffffff !important;
            background-color: #333333 !important;
        }
        
        .stSelectbox div[data-baseweb="select"] {
            color: white !important;
            background-color: #333333 !important;
        }
        
        .stSelectbox svg {
            fill: white !important;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🧠 Generic AI Text Generation")
st.caption("🚀 Your AI Pair Programmer with Debugging Superpowers")

# Sidebar Configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    selected_model = st.selectbox(
        "Choose Model",
        ["deepseek-r1:1.5b", "deepseek-r1:3b"],
        index=0
    )
    st.divider()
    st.markdown("### Model Capabilities")
    st.markdown("""
    - 🐍 Python Expert
    - 🐞 Debugging Assistant
    - 📝 Code Documentation
    - 💡 Solution Design
    """)
    st.divider()
    st.markdown("Built with [Ollama](https://ollama.ai/) | [LangChain](https://python.langchain.com/)")

# Initiate the chat engine
llm_engine = ChatOllama(
    model=selected_model,
    base_url="http://localhost:11434",
    temperature=0.3
)

# System prompt configuration
system_prompt = SystemMessagePromptTemplate.from_template(
    "You are an expert AI coding assistant. Provide concise, correct solutions "
    "with strategic print statements for debugging. Always respond in English."
)

# Session state management
if "message_log" not in st.session_state:
    st.session_state.message_log = [{"role": "ai", "content": "Hi! I'm a GenAI. How can I help you today? 💻"}]

# Chat container
chat_container = st.container()

# Display chat messages
with chat_container:
    for message in st.session_state.message_log:
        if message["role"] == "user":
            st.markdown(f'<div class="user-bubble">{message["content"]}</div>', unsafe_allow_html=True)
        elif message["role"] == "ai":
            st.markdown(f'<div class="ai-bubble">{message["content"]}</div>', unsafe_allow_html=True)

# Chat input and processing
user_query = st.chat_input("Type your question here...")

def generate_ai_response(prompt_chain):
    processing_pipeline = prompt_chain | llm_engine | StrOutputParser()
    return processing_pipeline.invoke({})

def build_prompt_chain():
    prompt_sequence = [system_prompt]
    for msg in st.session_state.message_log:
        if msg["role"] == "user":
            prompt_sequence.append(HumanMessagePromptTemplate.from_template(msg["content"]))
        elif msg["role"] == "ai":
            prompt_sequence.append(AIMessagePromptTemplate.from_template(msg["content"]))
    return ChatPromptTemplate.from_messages(prompt_sequence)

if user_query:
    # Add user message to log
    st.session_state.message_log.append({"role": "user", "content": user_query})
    
    # Generate AI response
    with st.spinner("🧠 Processing..."):
        prompt_chain = build_prompt_chain()
        ai_response = generate_ai_response(prompt_chain)
    
    # Add AI response to log
    st.session_state.message_log.append({"role": "ai", "content": ai_response})
    
    # Rerun to update chat display
    st.rerun()
