import os
import json
import streamlit as st
from openai import OpenAI
import kuzu  # Replaced neo4j with kuzu

# --- Yandex AI Studio Configuration ---
FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "your_folder_id_here")
API_KEY = os.getenv("YANDEX_API_KEY", "your_api_key_here")

MODEL_NAME = "deepseek-v4-flash/latest" 
MODEL_URI = f"gpt://{FOLDER_ID}/{MODEL_NAME}"

# --- Kuzu ---
KUZU_DB_PATH = "./expert_db"

client = OpenAI(
    api_key=API_KEY,
    project=FOLDER_ID,  
    base_url="https://ai.api.cloud.yandex.net/v1"
)

@st.cache_resource
def init_kuzu():
    """Initializes the embedded Kuzu database and sets up the required schema."""
    db = kuzu.Database(KUZU_DB_PATH)
    conn = kuzu.Connection(db)
    
    # Kuzu requires strict schemas. We create a generic Node table and a generic Rel table.
    try:
        conn.execute("CREATE NODE TABLE Entity(name STRING, PRIMARY KEY(name));")
    except Exception:
        pass  # Table already exists
        
    try:
        # We use a single relationship table called RELATION and store the edge type as a property
        conn.execute("CREATE REL TABLE RELATION(FROM Entity TO Entity, type STRING);")
    except Exception:
        pass  # Table already exists
        
    return conn

try:
    conn = init_kuzu()
except Exception as e:
    st.error(f"Failed to initialize Kuzu database: {e}")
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
    """Uses YandexGPT to extract Subject-Predicate-Object triples and saves to Kuzu."""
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
        for t in triples:
            rel_type = t['predicate'].upper().replace(" ", "_").replace("-", "_")
            
            # Kuzu Cypher: We MERGE the nodes, then MERGE the generic RELATION edge with a 'type' property
            query = """
            MERGE (s:Entity {name: $subject})
            MERGE (o:Entity {name: $object})
            MERGE (s)-[r:RELATION {type: $predicate}]->(o)
            """
            conn.execute(query, {
                "subject": t['subject'], 
                "object": t['object'], 
                "predicate": rel_type
            })
    return triples

def query_graph_and_synthesize(question):
    """GraphRAG Pipeline: Text -> Cypher -> DB -> Final Answer"""
    # 1. Generate Cypher (Updated prompt to teach LLM about Kuzu's generic RELATION table)
    cypher_prompt = f"""
    You are a Kuzu Cypher expert. Given a user question, write a Cypher query to answer it.
    The graph contains nodes labeled 'Entity' with a 'name' property.
    IMPORTANT: All relationships are stored in a single generic table called 'RELATION' with a string property 'type' (e.g., 'DEVELOPED', 'LOCATED_IN').
    Example query: MATCH (s:Entity)-[r:RELATION]->(o:Entity) WHERE r.type = 'DEVELOPED' RETURN s.name, o.name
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
        result = conn.execute(cypher_query)
        # Kuzu returns results row by row
        while result.has_next():
            db_records.append(result.get_next())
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

# --- Test LLM Connection ---
try:
    print(f"Testing connection to: {MODEL_URI}")
    response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=5
    )
    print("✅ LLM Connection successful!")
except Exception as e:
    print(f"❌ LLM Connection failed: {e}")

# --- Streamlit UI Setup ---
st.set_page_config(page_title="Sweet Plasma Expert System", page_icon="🤖")
st.title("🧠 Sweet Plasma Graph Expert System (Kùzu Edition)")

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
            with st.spinner("Querying Kùzu and reasoning..."):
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
    
    if st.button("Extract & Save to Kùzu"):
        if text_input:
            with st.spinner("YandexGPT is extracting entities..."):
                triples = extract_and_save_triples(text_input)
            
            if triples:
                st.success(f"Successfully extracted and saved {len(triples)} relationships to embedded Kùzu DB!")
                st.json(triples)
                st.info("💡 Tip: Switch to the 'Chat' tab to ask questions about this embedded graph data.")