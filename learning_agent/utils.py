from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings

def load_course_notes(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def split_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

def create_vectorstore(text_chunks, embedding_model=None):
    if embedding_model is None:
        embedding_model = OpenAIEmbeddings()
    return FAISS.from_texts(texts=text_chunks, embedding=embedding_model)