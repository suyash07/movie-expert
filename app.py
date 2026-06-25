import streamlit as st
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
import requests
from bs4 import BeautifulSoup

load_dotenv()

PERSIST_PATH = "./qdrant_db"
COLLECTION_NAME = "movie_scripts"

EXAMPLE_QUESTIONS = [
    "What does Obi-Wan say to Luke about the Force?",
    "How does Darth Vader reveal he is Luke's father?",
    "What is the plan to destroy the Death Star?",
    "What happens when Luke meets Yoda for the first time?",
    "How does Deadpool break the fourth wall in the script?",
    "What is the opening scene of Deadpool?",
    "Describe the first race scene in Cars 2.",
    "Who is the villain in Cars 2?",
]


def load_script_data(url, movie_title):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, "html.parser")
    script_raw = soup.find("pre").get_text()
    return Document(page_content=script_raw, metadata={"movie_title": movie_title})


@st.cache_resource(show_spinner="Initializing movie knowledge base...")
def get_rag_chain():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    client = QdrantClient(path=PERSIST_PATH)

    try:
        client.get_collection(COLLECTION_NAME)
        vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embeddings=embeddings,
        )
    except Exception:
        client.close()

        scripts = [
            {"title": "A New Hope", "url": "https://www.imsdb.com/scripts/Star-Wars-A-New-Hope.html"},
            {"title": "The Empire Strikes Back", "url": "https://www.imsdb.com/scripts/Star-Wars-The-Empire-Strikes-Back.html"},
            {"title": "Return of the Jedi", "url": "https://www.imsdb.com/scripts/Star-wars-Return-of-the-Jedi.html"},
            {"title": "Deadpool", "url": "https://imsdb.com/scripts/Deadpool.html"},
            {"title": "Cars 2", "url": "https://imsdb.com/scripts/Cars-2.html"},
        ]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True,
            separators=["\nINT.", "\nEXT.", "\n\n", "\n", " ", ""],
        )

        all_chunks = []
        for script in scripts:
            doc = load_script_data(script["url"], script["title"])
            chunks = splitter.split_documents([doc])
            all_chunks.extend(chunks)

        vector_store = QdrantVectorStore.from_documents(
            all_chunks,
            path=PERSIST_PATH,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )

    retriever = vector_store.as_retriever(search_kwargs={"k": 15})

    template = """You are a Movie Script Expert with knowledge of Star Wars (A New Hope, The Empire Strikes Back, Return of the Jedi), Deadpool, and Cars 2.
Use ONLY the following script excerpts to answer.
If the answer is partly contained, provide the best possible answer based on the text in the context.
If the answer isn't in the context, say "There is no information about this in the available movie scripts."

Context:
{context}

Question:
{question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )


st.set_page_config(
    page_title="Movie Script Expert",
    page_icon="🎬",
    layout="centered",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&family=Exo+2:wght@300;400;600&display=swap');

/* Page background */
.stApp {
    background: #000510;
    background-image:
        radial-gradient(ellipse at 15% 50%, rgba(10,20,60,.35) 0%, transparent 55%),
        radial-gradient(ellipse at 85% 20%, rgba(20,10,50,.25) 0%, transparent 45%);
}

/* Hide default header/footer chrome */
#MainMenu, footer, header { visibility: hidden; }

/* Hero title */
.sw-hero {
    text-align: center;
    padding: 1.6rem 0 0.8rem;
    border-bottom: 1px solid rgba(255,213,79,.18);
    margin-bottom: 0.5rem;
}
.sw-hero h1 {
    font-family: 'Orbitron', monospace;
    font-size: 2rem;
    font-weight: 900;
    color: #FFD54F;
    text-shadow: 0 0 22px rgba(255,213,79,.5), 0 0 45px rgba(255,213,79,.2);
    letter-spacing: .14em;
    margin: 0;
}
.sw-hero p {
    color: #7fa8c0;
    font-family: 'Exo 2', sans-serif;
    font-size: .85rem;
    margin-top: .45rem;
    letter-spacing: .06em;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: rgba(5,10,30,.7) !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,213,79,.12) !important;
    margin-bottom: .6rem !important;
    font-family: 'Exo 2', sans-serif !important;
    color: #e8d5a3 !important;
}

/* User message accent */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    border-color: rgba(100,160,255,.2) !important;
    background: rgba(20,35,80,.55) !important;
}

/* Chat input */
[data-testid="stChatInputTextArea"] {
    background: rgba(5,10,30,.9) !important;
    border: 1px solid rgba(255,213,79,.3) !important;
    color: #e8d5a3 !important;
    font-family: 'Exo 2', sans-serif !important;
    border-radius: 8px !important;
}
[data-testid="stChatInputTextArea"]:focus {
    border-color: rgba(255,213,79,.7) !important;
    box-shadow: 0 0 10px rgba(255,213,79,.15) !important;
}

/* Example buttons */
.sw-examples {
    display: flex;
    flex-wrap: wrap;
    gap: .45rem;
    margin: .8rem 0;
}
.sw-examples p {
    font-family: 'Exo 2', sans-serif;
    font-size: .72rem;
    color: rgba(155,130,80,.8);
    text-transform: uppercase;
    letter-spacing: .09em;
    width: 100%;
    margin: 0 0 .3rem;
}

/* Stray text */
p, li, span { font-family: 'Exo 2', sans-serif !important; color: #e8d5a3 !important; }

/* Divider */
hr { border-color: rgba(255,213,79,.15) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,.3); }
::-webkit-scrollbar-thumb { background: rgba(255,213,79,.3); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(255,213,79,.55); }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="sw-hero">
  <h1>&#127916; MOVIE SCRIPT EXPERT &#127916;</h1>
  <p>Ask anything about &mdash;
     Star Wars: A New Hope &bull; The Empire Strikes Back &bull; Return of the Jedi &bull; Deadpool &bull; Cars 2</p>
</div>
""", unsafe_allow_html=True)

rag_chain = get_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Example question buttons (only shown when chat is empty)
if not st.session_state.messages:
    st.markdown('<div class="sw-examples"><p>Sample questions</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(q, key=f"ex_{i}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": q})
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("Searching the scripts..."):
                    answer = rag_chain.invoke(q)
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()

# Chat input
if prompt := st.chat_input("Ask a question about any of the movie scripts..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching the scripts..."):
            answer = rag_chain.invoke(prompt)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
