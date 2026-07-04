import os
import re
import json
import streamlit as st
from openai import OpenAI
import kuzu

FOLDER_ID = os.getenv("YANDEX_FOLDER_ID", "b1ggusvist6c2sia1dno")
API_KEY = os.getenv("YANDEX_API_KEY", "AQVNz5bdfFTODI2S81MpjmHGLzoRf8OmRRFKxa1e")

MODEL_NAME = "deepseek-v4-flash/latest" 
MODEL_URI = f"gpt://{FOLDER_ID}/{MODEL_NAME}"

# "C:/Users/Admin/Documents/GitHub/Nornickel_Hack_2026/sweet_plasma_app"

KUZU_DB_PATH = "./expert_db"
LLM_base_url="https://ai.api.cloud.yandex.net/v1"
# LLM_base_url="http://127.0.0.1:8080/v1"


# client = OpenAI(
#     # api_key=os.environ["DEEPSEEK_API_KEY"],
#     # base_url="https://api.deepseek.com"

#     api_key=os.environ["LOCAL_LLM_KEY"],
#     base_url="http://127.0.0.1:8080/v1"

# )

# response = client.chat.completions.create(
#     model="deepseek-v4-flash",
#     messages=[{"role": "user", "content": "Hello!"}]
# )
# print(response.choices[0].message.content)

METALLURGY_SYNONYMS = {
    r"\bштейн\b": "matte ( metallurgy )",
    r"\bПВП\b": "Flash Smelting Furnace",
    r"\bпечь взвешенной плавки\b": "Flash Smelting Furnace",
    r"\bкатолит\b": "catholyte",
    r"\bанолит\b": "anolyte",
    r"\bОИП\b": "Internal R&D Report (ОИП)",
    r"\bтехногенный ангидрит\b": "technogenic gypsum / synthetic anhydrite"
}

def normalize_metallurgical_text(text: str) -> str:
    for pattern, replacement in METALLURGY_SYNONYMS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text

def chunk_text(text: str, max_chars: int = 3000, overlap: int = 200) -> list:
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start += max_chars - overlap
    return chunks

def extract_text_from_file(file) -> str:
    text = ""
    if file.name.endswith(('.txt', '.md', '.csv')):
        text = file.read().decode('utf-8')
    elif file.name.endswith('.pdf'):
        try:
            import pypdf
            reader = pypdf.PdfReader(file)
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        except ImportError:
            st.error("pypdf is required for PDF files. Install via: pip install pypdf")
    elif file.name.endswith('.docx'):
        try:
            import docx
            doc = docx.Document(file)
            for para in doc.paragraphs:
                text += para.text + "\n"
        except ImportError:
            st.error("python-docx is required for DOCX files. Install via: pip install python-docx")
    else:
        st.warning(f"Unsupported file format: {file.name}")
    return text

ALLOWED_NODES = [
    "Material",
    "Process",
    "Equipment",
    "Parameter",
    "Expert",
    "Facility",
    "Geography",
    "ResearchObject"
]

ALLOWED_RELATIONSHIPS = [
    "TREATS",
    "PRODUCES",
    "USES_EQUIPMENT",
    "OPERATES_AT",
    "LOCATED_IN",
    "AUTHORED_BY",
    "DESCRIBES",
    "VALIDATES",
    "CONTRADICTS"
]

client = OpenAI(
    api_key=API_KEY,
    project=FOLDER_ID,  
    # base_url="https://ai.api.cloud.yandex.net/v1"
    base_url=LLM_base_url


)

@st.cache_resource
def init_kuzu():
    db = kuzu.Database(KUZU_DB_PATH)
    conn = kuzu.Connection(db)
    try:
        conn.execute("CREATE NODE TABLE Entity(name STRING, category STRING, PRIMARY KEY(name));")
    except Exception:
        pass
    try:
        conn.execute("CREATE REL TABLE RELATION(FROM Entity TO Entity, type STRING);")
    except Exception:
        pass
    return conn

try:
    conn = init_kuzu()
except Exception as e:
    st.error(f"Failed to initialize Kuzu database: {e}")
    st.stop()

def clean_llm_response(text: str) -> str:
    text = text.strip()
    if text.startswith("```json"): text = text[7:]
    elif text.startswith("```cypher"): text = text[9:]
    elif text.startswith("```"): text = text[3:]
    if text.endswith("```"): text = text[:-3]
    return text.strip()

def extract_and_save_triples(text: str, source_name: str = "Manual Input") -> int: # <-
    normalized_text = normalize_metallurgical_text(text)
    prompt = f"""
    You are a metallurgical knowledge graph expert. 
    Pre-processed Text: "{normalized_text}"

    Extract entities and relationships into a strict JSON list of dictionaries.
    ALLOWED NODE CATEGORIES: {ALLOWED_NODES}
    ALLOWED RELATIONSHIP TYPES: {ALLOWED_RELATIONSHIPS}

    Each dictionary must have exactly these keys:
    - 'subject': string
    - 'subject_type': string (MUST be exactly one of the ALLOWED NODE CATEGORIES)
    - 'predicate': string (MUST be exactly one of the ALLOWED RELATIONSHIP TYPES)
    - 'object': string
    - 'object_type': string (MUST be exactly one of the ALLOWED NODE CATEGORIES)

    Return ONLY the raw JSON list. No markdown, no explanations.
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
        return 0
        
    inserted_count = 0
    extracted_entities = set()
    
    for t in triples:
        subj_type = t.get('subject_type', 'Material')
        obj_type = t.get('object_type', 'Material')
        rel_type = t.get('predicate', 'TREATS')
        
        if subj_type not in ALLOWED_NODES: subj_type = "Material"
        if obj_type not in ALLOWED_NODES: obj_type = "Material"
        if rel_type not in ALLOWED_RELATIONSHIPS: rel_type = "TREATS"
        
        try:
            conn.execute("MERGE (s:Entity {name: $subject})", {"subject": t['subject']})
            conn.execute("MERGE (o:Entity {name: $object})", {"object": t['object']})
            conn.execute("MATCH (s:Entity {name: $subject}) SET s.category = $category", 
                         {"subject": t['subject'], "category": subj_type})
            conn.execute("MATCH (o:Entity {name: $object}) SET o.category = $category", 
                         {"object": t['object'], "category": obj_type})
            conn.execute("""
                MATCH (s:Entity {name: $subject})
                MATCH (o:Entity {name: $object})
                MERGE (s)-[r:RELATION {type: $predicate}]->(o)
            """, {"subject": t['subject'], "object": t['object'], "predicate": rel_type})
            
            extracted_entities.add(t['subject'])
            extracted_entities.add(t['object'])
            inserted_count += 1
        except Exception:
            pass

    conn.execute("MERGE (s:Entity {name: $subject})", {"subject": source_name})
    conn.execute("MATCH (s:Entity {name: $subject}) SET s.category = $category", 
                 {"subject": source_name, "category": "ResearchObject"})
                 
    for entity in extracted_entities:
        try:
            conn.execute("""
                MATCH (s:Entity {name: $subject})
                MATCH (o:Entity {name: $object})
                MERGE (s)-[r:RELATION {type: 'DESCRIBES'}]->(o)
            """, {"subject": source_name, "object": entity})
        except Exception:
            pass
            
    return inserted_count

def query_graph_and_synthesize(question: str): # <-
    cypher_prompt = f"""
    You are a Kuzu Cypher expert. Given a user question, write a Cypher query to answer it.
    The graph contains nodes labeled 'Entity' with properties 'name' (STRING) and 'category' (STRING).
    Allowed categories: {ALLOWED_NODES}
    
    All relationships are stored in a single generic table called 'RELATION' with a string property 'type'.
    Allowed relationship types: {ALLOWED_RELATIONSHIPS}
    
    Example query to find what a process produces: 
    MATCH (p:Entity)-[r:RELATION]->(m:Entity) 
    WHERE p.category = 'Process' AND r.type = 'PRODUCES' 
    RETURN p.name, m.name
    
    Return ONLY the raw Cypher query string. No markdown, no explanations.
    Question: "{question}"
    """
    
    cypher_response = client.chat.completions.create(
        model=MODEL_URI,
        messages=[{"role": "user", "content": cypher_prompt}],
        temperature=0.0
    )
    cypher_query = clean_llm_response(cypher_response.choices[0].message.content)
    
    db_records = []
    try:
        result = conn.execute(cypher_query)
        while result.has_next():
            db_records.append(result.get_next())
    except Exception as e:
        return f"Cypher execution failed: {str(e)}\nQuery was: {cypher_query}", cypher_query

    synthesis_prompt = f"""
    You are an expert metallurgical system assistant. 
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

st.set_page_config(page_title="Sweet Plasma Expert System", page_icon="🤖")
st.title("🧠 Sweet Plasma Graph Expert System")

if "messages" not in st.session_state:
    st.session_state.messages = []

tab_chat, tab_ingest = st.tabs(["🔍 Chat with Expert System", "📥 Ingest Knowledge"])

with tab_chat:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your graph database..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Querying and reasoning..."):
                full_response, cypher_used = query_graph_and_synthesize(prompt)
            
            st.markdown(full_response)
            with st.expander("🔍 View generated Cypher query"):
                st.code(cypher_used, language="cypher")

        st.session_state.messages.append({"role": "assistant", "content": full_response})

with tab_ingest:
    st.subheader("Add Knowledge to the Graph")
    
    ingest_option = st.radio("Choose ingestion method:", ["Paste Text", "Upload Files"])
    
    if ingest_option == "Paste Text":
        text_input = st.text_area(
            "Paste unstructured text here:", 
            height=200,
            placeholder="Example: В печи взвешенной плавки (ПВП) сульфидный концентрат плавится с образованием штейна..."
        )
        
        if st.button("Extract & Save Text"):
            if text_input:
                with st.spinner("Processing and saving to graph..."):
                    count = extract_and_save_triples(text_input, source_name="Manual Input")
                if count > 0:
                    st.success(f"Successfully processed and saved {count} relationships to the database.")
                    
    else:
        uploaded_files = st.file_uploader(
            "Upload documents", 
            type=['txt', 'md', 'pdf', 'docx'], 
            accept_multiple_files=True
        )
        
        if st.button("Process & Save Files"):
            if uploaded_files:
                total_count = 0
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Processing {uploaded_file.name}...")
                    file_text = extract_text_from_file(uploaded_file)
                    
                    if file_text:
                        chunks = chunk_text(file_text)
                        for chunk in chunks:
                            count = extract_and_save_triples(chunk, source_name=uploaded_file.name)
                            total_count += count
                            
                    progress_bar.progress((i + 1) / len(uploaded_files))
                    
                status_text.text("Done!")
                if total_count > 0:
                    st.success(f"Successfully processed files and saved {total_count} relationships to the database.")
                else:
                    st.warning("No relationships were extracted from the uploaded files.")