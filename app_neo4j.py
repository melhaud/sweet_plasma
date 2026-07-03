import os
import json
import streamlit as st
from openai import OpenAI
from neo4j import GraphDatabase

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "your_folder_id_here")
API_KEY = os.getenv("YANDEX_API_KEY", "your_api_key_here")

# MODEL_NAME = "deepseek-v4-flash/latest" 
# # Fallback dynamically uses the FOLDER_ID if MODEL_URI is not set in the environment
# MODEL_URI = os.getenv("MODEL_URI", f"gpt://{FOLDER_ID}/{MODEL_NAME}") # f"gpt://{FOLDER_ID}/yandexgpt")

MODEL_NAME = "deepseek-v4-flash/latest" # "yandexgpt-5-pro" # os.getenv("MODEL_NAME", "model_name")
MODEL_URI = f"gpt://{FOLDER_ID}/{MODEL_NAME}" # os.getenv("MODEL_URI", "your_model_uri_here") # f"gpt://{FOLDER_ID}/{MODEL_NAME}"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "your_password")


client = OpenAI(
    api_key=API_KEY,
    project=FOLDER_ID,  
    base_url="https://ai.api.cloud.yandex.net/v1"
)

@st.cache_resource
def init_neo4j():
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

try:
    driver = init_neo4j()
except Exception as e:
    st.error(f"Failed to connect to Neo4j: {e}. Ensure the Docker container is running.")
    st.stop()

# --- Helper Functions for Expert System ---
def clean_llm_response(text):
    """LLMs often wrap JSON or Cypher in markdown code blocks. This cleans them."""
    text = text.strip()
    if text.startswith("```json"): text = text[7:]
    elif text.startswith("```cypher"): text = text[9:]
    elif text.startswith("```"): text = text[3:]
    
    if text.endswith("```"): text = text[:-3]
    return text.strip()

def extract_and_save_triples(text):
    """Uses YandexGPT to extract Subject-Predicate-Object triples and saves to Neo4j."""
    prompt = f"""
    You are a knowledge graph expert. Extract entities and relationships from the text below.
    Return ONLY a valid JSON list of dictionaries. 
    Each dictionary must have exactly three keys: 'subject', 'predicate', 'object'.
    Make predicates UPPERCASE and use underscores (e.g., WORKS_FOR, LOCATED_IN).
    
    Text: "{text}"
    """
    
    response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    
    raw_json = clean_llm_response(response.choices[0].message.content)
    triples = []
    try:
        triples = json.loads(raw_json)
    except json.JSONDecodeError:
        st.error("Failed to parse LLM JSON response. Please try again.")
        return []
        
    if triples:
        with driver.session() as session:
            for t in triples:
                rel_type = t['predicate'].upper().replace(" ", "_").replace("-", "_")
                query = f"""
                MERGE (s:Entity {{name: $subject}})
                MERGE (o:Entity {{name: $object}})
                MERGE (s)-[:{rel_type}]->(o)
                """
                session.run(query, subject=t['subject'], object=t['object'])
    return triples

def query_graph_and_synthesize(question):
    """GraphRAG Pipeline: Text -> Cypher -> DB -> Final Answer"""
    # 1. Generate Cypher
    cypher_prompt = f"""
    You are a Neo4j expert. Given a user question, write a Cypher query to answer it.
    The graph contains nodes labeled 'Entity' with a 'name' property.
    Return ONLY the raw Cypher query string. No markdown, no explanations.
    Question: "{question}"
    """
    
    cypher_response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": cypher_prompt}],
        temperature=0.0
    )
    cypher_query = clean_llm_response(cypher_response.choices[0].message.content)
    
    # 2. Execute Cypher
    db_records = []
    try:
        with driver.session() as session:
            result = session.run(cypher_query)
            db_records = [record.values() for record in result]
    except Exception as e:
        return f"Cypher execution failed: {str(e)}\nQuery was: {cypher_query}", cypher_query

    # 3. Synthesize Answer
    synthesis_prompt = f"""
    You are an expert system assistant. 
    The user asked: "{question}"
    The database query returned this data: {str(db_records)}
    Provide a clear, natural language answer based ONLY on the database data.
    """
    
    final_response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": synthesis_prompt}],
        temperature=0.3
    )
    
    return final_response.choices[0].message.content, cypher_query


try:
    print(f"Testing connection to: {MODEL_URI}")
    response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=5
    )
    print("✅ Connection successful!")
except Exception as e:
    print(f"❌ Connection failed: {e}")

# --- Streamlit UI Setup ---
st.set_page_config(page_title="Sweet Plasma Expert System", page_icon="🤖")
st.title("🧠 Sweet Plasma Graph Expert System")

if "messages" not in st.session_state:
    st.session_state.messages = []

tab_chat, tab_ingest = st.tabs(["🔍 Chat with Expert System", "📥 Ingest Knowledge"])

# GraphRAG chat
with tab_chat:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your graph database..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            # Note: We use standard synchronous API calls here instead of streaming.
            # Because GraphRAG requires 3 sequential steps (Generate Cypher -> Run Query -> Synthesize), 
            # streaming introduces complex UI rerun issues.
            with st.spinner("Querying Neo4j and reasoning..."):
                full_response, cypher_used = query_graph_and_synthesize(prompt)
            
            st.markdown(full_response)
            with st.expander("🔍 View generated Cypher query"):
                st.code(cypher_used, language="cypher")

        st.session_state.messages.append({"role": "assistant", "content": full_response})

# --- Tab 2: Knowledge Ingestion ---
with tab_ingest:
    st.subheader("Add Knowledge to the Graph")
    text_input = st.text_area(
        "Paste unstructured text here:", 
        height=200,
        placeholder="Example: Albert Einstein developed the theory of relativity. He was born in Ulm, Germany."
    )
    
    if st.button("Extract & Save to Neo4j"):
        if text_input:
            with st.spinner("YandexGPT is extracting entities..."):
                triples = extract_and_save_triples(text_input)
            
            if triples:
                st.success(f"Successfully extracted and saved {len(triples)} relationships to Neo4j!")
                st.json(triples)
                st.info("💡 Tip: Switch to the 'Chat' tab to ask questions about this data, or view the visual graph at http://localhost:7474")