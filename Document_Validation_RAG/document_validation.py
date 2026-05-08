import chromadb,langchain_core,langchain_openai,langchain
import langchain_community
import tiktoken
import os

from langchain_community.vectorstores import chroma
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_openai import OpenAI
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import DirectoryLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain import embeddings
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

os.environ['OPENAI_API_KEY'] =""

loader = DirectoryLoader("./data/", glob = "./*.txt", loader_cls= TextLoader,loader_kwargs={
        "encoding": "utf-8",
        "autodetect_encoding": True
    })

document = loader.load()

# for i, doc in enumerate(document):
#     print(f"\n===== Document {i+1} =====")
#     print(doc.page_content)

text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 200)
text = text_splitter.split_documents(document)  


persist_directory = 'db'
embedding = OpenAIEmbeddings()

#print(embedding)

from langchain_community.vectorstores import Chroma

vectordb = Chroma.from_documents(documents=text,
                                 embedding=embedding,
                                 persist_directory=persist_directory)
vectordb.persist()
vectordb = None
vectordb = Chroma(persist_directory=persist_directory,
                  embedding_function=embedding)


#<-------------------Make a Retreiver----------------------->
retriever = vectordb.as_retriever()

vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
docs = vectordb.similarity_search("How much money did Microsoft raise?")

#print(len(docs))


#Make a chain

ll = OpenAI()

print(ll)

from langchain_classic.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(llm=OpenAI(),
                                  chain_type="stuff",
                                  retriever=retriever,
                                  return_source_documents=True)



## Cite sources
def process_llm_response(llm_response):
    print(llm_response['result'])
    print('\n\nSources:')
    for source in llm_response["source_documents"]:
        print(source.metadata['source'])


# full example
query = "How much money did Microsoft raise?"
llm_response = qa_chain.invoke(query)
process_llm_response(llm_response)    


query = "What is the news about Pando?"
llm_response = qa_chain.invoke(query)
process_llm_response(llm_response)







