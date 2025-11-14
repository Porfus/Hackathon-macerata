# app.py - VERSIONE COMPLETA CON UI E SCANNER
import streamlit as st
import os
from streamlit_option_menu import option_menu

# Nuovi import per la scansione
from PIL import Image
from pyzbar.pyzbar import decode  # Questa riga ora funzionerà!

# --- LIBRERIE LANGCHAIN (INVARIATE) ---
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# --- CONFIGURAZIONE PAGINA E STILE ---
st.set_page_config(
    page_title="EcoGuida AI",
    page_icon="♻️",
    layout="centered"
)

# Funzione per caricare il CSS personalizzato
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

# Carica il nostro file CSS (assicurati che esista un file 'style.css' nella stessa cartella)
local_css("style.css")

# --- INIZIO LOGICA APP (INVARIATA) ---
os.environ["GOOGLE_API_KEY"] = "AIzaSyCXBALEaHh78eEY5XhQwzR-htywT3yo104" # <-- INSERISCI LA TUA CHIAVE QUI

@st.cache_resource
def load_and_process_data():
    loader = DirectoryLoader('data/', glob="**/*.pdf", loader_cls=PyPDFLoader, use_multithreading=True, show_progress=True)
    documents = loader.load()
    txt_loader = DirectoryLoader('data/', glob="**/*.txt", show_progress=True)
    documents.extend(txt_loader.load())
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    texts = text_splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = Chroma.from_documents(texts, embeddings, persist_directory="./chroma_db")
    vectordb.persist()
    return vectordb

with st.spinner("Avvio dell'assistente in corso... (potrebbe richiedere un momento la prima volta)"):
    db = load_and_process_data()

prompt_template = """
Usa i seguenti pezzi di contesto per rispondere alla domanda.
Rispondi in modo chiaro, conciso e amichevole, come un assistente comunale.
Se non conosci la risposta basandoti sul contesto, dì onestamente che non hai questa informazione, non inventare una risposta.
Fornisci sempre risposte pratiche.

Contesto: {context}
Domanda: {question}
Risposta utile:
"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

llm = ChatGoogleGenerativeAI(model="gemini-1.0-pro", temperature=0.2, convert_system_message_to_human=True)
retriever = db.as_retriever(search_kwargs={"k": 4})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)

def get_ai_response(question):
    with st.spinner("Sto cercando la risposta migliore..."):
        result = qa_chain.invoke({"query": question})
        return result

# --- INIZIO UI STREAMLIT CON MENU ---

with st.sidebar:
    selected = option_menu(
        "EcoGuida AI",
        ["Assistente AI", "Scansione Prodotto", "Informazioni"],
        icons=["chat-dots-fill", "upc-scan", "info-circle-fill"],
        menu_icon="recycle",
        default_index=0,
    )

if selected == "Assistente AI":
    st.title("♻️ Assistente EcoGuida")
    st.write("Chiedimi tutto sulla gestione dei rifiuti nella tua città!")

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown("""
        **Esempi di domande:**
        - *Dove butto il cartone della pizza?*
        - *Quando passano a ritirare la plastica?*
        - *Quali sono gli orari dell'isola ecologica?*
        """)
        user_question = st.text_input("La tua domanda:", key="chat_input")
        if st.button("Chiedi all'EcoGuida", key="chat_button"):
            if user_question:
                result = get_ai_response(user_question)
                st.subheader("Risposta:")
                st.write(result["result"])
                with st.expander("Mostra le fonti utilizzate"):
                    for doc in result["source_documents"]:
                        st.write("---")
                        st.write(f"**Fonte:** `{doc.metadata.get('source', 'N/A')}`")
                        st.write(doc.page_content)
        st.markdown('</div>', unsafe_allow_html=True)

if selected == "Scansione Prodotto":
    st.title("🔎 Scansiona il Codice a Barre")
    st.write("Inquadra il codice a barre di un prodotto per sapere come smaltirlo correttamente.")
    
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        uploaded_image = st.camera_input("Attiva la fotocamera e inquadra il codice", key="barcode_camera")
        
        if uploaded_image is not None:
            image = Image.open(uploaded_image)
            st.image(image, caption="Immagine catturata", use_column_width=True)
            
            decoded_objects = decode(image)
            if not decoded_objects:
                st.warning("Nessun codice a barre trovato. Prova a scattare una foto più nitida e con buona luce.")
            else:
                for obj in decoded_objects:
                    barcode_data = obj.data.decode("utf-8")
                    st.success(f"Codice a barre trovato! Valore: {barcode_data}")
                    
                    # SIMULAZIONE: in un hackathon non abbiamo un DB di prodotti,
                    # quindi simuliamo un risultato e passiamolo all'AI.
                    # In un progetto reale, qui si farebbe una chiamata a un'API come OpenFoodFacts.
                    product_name = "bottiglia di plastica" # Risultato simulato
                    st.info(f"Il codice corrisponde a: **{product_name}** (simulato). Chiedo all'AI come smaltirlo...")
                    
                    question_for_ai = f"Come si smaltisce correttamente una {product_name}?"
                    result = get_ai_response(question_for_ai)
                    
                    st.subheader(f"Istruzioni di smaltimento per: {product_name}")
                    st.write(result["result"])

        st.markdown('</div>', unsafe_allow_html=True)

if selected == "Informazioni":
    st.title("ℹ️ Informazioni sul Progetto")
    st.write("Questa applicazione è stata sviluppata per l'Hackathon [Nome Hackathon].")
    
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.subheader("Tecnologie Utilizzate")
        st.markdown("""
        - **Frontend:** Streamlit
        - **Orchestrazione AI:** LangChain
        - **Modello Linguistico (LLM):** Google Gemini Pro
        - **Database Vettoriale:** ChromaDB
        - **Embedding:** Hugging Face `all-MiniLM-L6-v2`
        - **Scansione Codici:** Pyzbar
        """)
        st.subheader("Team")
        st.markdown("""
        - [Il tuo nome]
        - [Nome compagno 1]
        - [Nome compagno 2]
        """)
        st.markdown('</div>', unsafe_allow_html=True)