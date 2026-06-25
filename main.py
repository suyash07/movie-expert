import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
llm = ChatOpenAI(model="gpt-4o", temperature=0)

PERSIST_PATH = "./qdrant_db"
COLLECTION_NAME = "movie_scripts"

def load_script_data(url, movie_title):
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    script_raw = soup.find('pre').get_text()

    return Document(page_content=script_raw, metadata={"movie_title": movie_title})


def main():
    client = None
    vector_store = None

    try:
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
                {
                    "title": "A New Hope",
                    "url": "https://www.imsdb.com/scripts/Star-Wars-A-New-Hope.html"
                },
                {
                    "title": "The Empire Strikes Back",
                    "url": "https://www.imsdb.com/scripts/Star-Wars-The-Empire-Strikes-Back.html"
                },
                {
                    "title": "Return of the Jedi",
                    "url": "https://www.imsdb.com/scripts/Star-wars-Return-of-the-Jedi.html"
                },
                {
                    "title": "Deadpool",
                    "url": "https://imsdb.com/scripts/Deadpool.html"
                },
                {
                    "title": "Cars 2",
                    "url": "https://imsdb.com/scripts/Cars-2.html"
                },
            ]

            script_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                add_start_index=True,
                separators=["\nINT.", "\nEXT.", "\n\n", "\n", " ", ""],
            )

            all_chunks = []
            for script in scripts:
                document = load_script_data(script["url"], script["title"])
                chunks = script_splitter.split_documents([document])
                all_chunks.extend(chunks)
                print(f"Processed {script['title']} with {len(chunks)} chunks.")

            # embedding the chunks using OpenAI embeddings
            vector_store = QdrantVectorStore.from_documents(
                all_chunks,
                path=PERSIST_PATH,
                collection_name=COLLECTION_NAME,
                embedding=embeddings,
            )

        retriever = vector_store.as_retriever(search_kwargs={"k": 15})

        template = """
        You are a Movie Script Expert with knowledge of Star Wars (A New Hope, The Empire Strikes Back, Return of the Jedi), Deadpool, and Cars 2.
        Use ONLY the following script excerpts to answer.
        If the answer is partly contained, provide the best possible answer based on the text in the context.
        If the answer isn't in the context, say "There is no information about this in the available movie scripts."

        Context:
        {context}

        Question:
        {question}

        Answer:"""

        prompt = ChatPromptTemplate.from_template(template)

        # rag_chain is a chain that retrieves relevant script excerpts based on the user's question and generates an answer using the LLM.
        rag_chain = (
            {
                "context": retriever,
                "question": RunnablePassthrough(),
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        print("Movie Script RAG System Initialized. You can now ask questions about the scripts.")
        while True:
            user_question = input("Ask a question about the movie scripts (or type 'exit' to quit): ")
            if user_question.lower() == 'exit':
                break

            answer = rag_chain.invoke(user_question)
            print(f"Answer: {answer}\n")

    except RuntimeError as e:
        if "already accessed by another instance" in str(e):
            raise RuntimeError(
                "Qdrant local storage is already in use by another process. "
                "Stop the other script/process or use Qdrant server mode for concurrent access."
            ) from e
        raise
    finally:
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
