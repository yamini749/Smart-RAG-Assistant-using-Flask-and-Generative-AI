import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_documents():
    all_docs = []

    for file in os.listdir("data"):
        if file.endswith(".pdf"):
            path = os.path.join("data", file)
            loader = PyPDFLoader(path)
            docs = loader.load()
            all_docs.extend(docs)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    return splitter.split_documents(all_docs)