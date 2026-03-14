import os
import requests
import shutil
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

# --- CONFIGURACIÓN DE RUTAS DINÁMICAS (HF COMPLIANT) ---
# Usamos el directorio home del usuario asignado por Hugging Face
HOME_DIR = os.path.expanduser("~")
DB_PATH = os.path.join(HOME_DIR, "db_faiss_sia")
TEMP_CACHE_DIR = os.path.join(HOME_DIR, "huggingface_cache")

# Configuración de variables de entorno para caché
os.environ['TRANSFORMERS_CACHE'] = TEMP_CACHE_DIR
os.environ['HF_HOME'] = TEMP_CACHE_DIR
os.makedirs(DB_PATH, exist_ok=True)
os.makedirs(TEMP_CACHE_DIR, exist_ok=True)

# IDs de Drive confirmados para SIA-AGRO
URL_FAISS = "https://drive.google.com/uc?export=download&id=..." # ejemplo: 1AEELhteRo-EAHDql_CKYHpd0synwG7Bc
URL_PKL   = "https://drive.google.com/uc?export=download&id=..." # ejemplo: 1xMMOVrq4EZtMDXERcXcZuLmcnRz9rz2z

app = FastAPI(title="SIA-AGRO Intelligence API")

# --- FUNCIONES DE SOPORTE ---

def download_file(url, filename):
    local_path = os.path.join(DB_PATH, filename)
    if not os.path.exists(local_path):
        print(f"Descargando {filename}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(local_path, 'wb') as f:
            shutil.copyfileobj(response.raw, f)
        print(f"✓ {filename} descargado.")
    else:
        print(f"✓ {filename} ya existe localmente.")

def download_sia_db():
    # Asegura que la carpeta exista antes de descargar
    os.makedirs(DB_PATH, exist_ok=True)
    download_file(URL_FAISS, "index.faiss")
    download_file(URL_PKL, "index.pkl")

def load_brain():
    download_sia_db()
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        cache_folder=TEMP_CACHE_DIR,
        model_kwargs={'device': 'cpu'}
    )
    
    # Carga de FAISS con deserealización permitida
    vectorstore = FAISS.load_local(
        DB_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    # En HF, la API Key se lee de los "Secrets" del Space
    # He dejado tu clave como fallback, pero se recomienda usar variables de entorno
    api_key = os.getenv("GROQ_API_KEY", "tu_api_aqui")
    
    llm = ChatGroq(
        temperature=0.2, 
        model_name="llama-3.3-70b-versatile",
        groq_api_key=api_key
    )
    
    return vectorstore.as_retriever(search_kwargs={"k": 3}), llm

# --- INICIALIZACIÓN GLOBAL ---
intent_chain = None
rag_chain = None

try:
    retriever, llm = load_brain()
    
    # Definición de Prompts
    INTENT_PROMPT = PromptTemplate.from_template("""Eres el clasificador de SIA-AGRO. 
    Responde SOLO con una palabra en mayúsculas: SALUDO, AGRICULTURA u OTRO.
    Mensaje: {query}
    Categoría:""")
    
    RAG_PROMPT = PromptTemplate.from_template("""Eres el asistente técnico de SIA-AGRO.
    Contexto: {context}
    Pregunta: {question}
    Respuesta técnica y clara (máximo 3 párrafos):""")

    # Construcción de Cadenas
    intent_chain = (INTENT_PROMPT | llm)
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()} 
        | RAG_PROMPT 
        | llm
    )
    print("✓ Cerebro de SIA-AGRO cargado exitosamente.")
except Exception as e:
    print(f"Error CRÍTICO cargando SIA-AGRO: {e}")

# --- MODELO DE DATOS ---

class QueryRequest(BaseModel):
    query: str

# --- ENDPOINTS ---

@app.get("/")
def read_root():
    return {"status": "SIA-AGRO API is running", "model": "Llama 3.3 70B"}

@app.post("/query")
async def process_query(request: QueryRequest):
    if not intent_chain or not rag_chain:
        return {"error": "El sistema no está listo. Revisa los logs de inicialización."}
    
    try:
        # 1. Clasificar intención
        intent_res = intent_chain.invoke({"query": request.query})
        intent = intent_res.content.strip().upper()
        
        # Limpieza básica por si el modelo devuelve texto extra
        if "AGRICULTURA" in intent:
            resp = rag_chain.invoke(request.query)
            return {"intent": "AGRICULTURA", "response": resp.content}
        elif "SALUDO" in intent:
            return {
                "intent": "SALUDO", 
                "response": "¡Hola! Soy el asistente de SIA-AGRO. Puedo ayudarte con dudas sobre plagas, cultivos y mantenimiento preventivo. ¿Qué necesitas saber?"
            }
        else:
            return {
                "intent": "OTRO", 
                "response": "Lo siento, mi especialidad es la gestión agrícola en SIA-AGRO. ¿Tienes alguna duda sobre plagas o mantenimiento?"
            }
    except Exception as e:
        return {"error": f"Error al procesar la consulta: {str(e)}"}