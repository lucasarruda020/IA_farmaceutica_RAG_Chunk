import os

# Open AI 
from openai import OpenAI

# Loader de documentos PDF
from langchain_community.document_loaders import PyPDFLoader

# Divisão de texto em blocos
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Embeddings (forma correta e atual)
from langchain_openai import OpenAIEmbeddings

# Banco vetorial
from langchain_community.vectorstores import Chroma

# LLM
from langchain_openai import ChatOpenAI
# QA
from langchain.chains import RetrievalQA



import random



caminhos_bulas = [
    '/Users/lucasarruda/Study/Alura/RAG_com_LLM_LangChain/projeto2/dipirona.pdf'
    '/Users/lucasarruda/Study/Alura/RAG_com_LLM_LangChain/projeto2/paracetamol.pdf'
]

documentos = []

for caminho in caminhos_bulas:
    loader = PyPDFLoader(caminho)

    docs = loader.load()

    for doc in docs:
        doc.metadata['medicamento'] = caminho.split("/")[-1].replace(".pdf", "")

    documentos.extend(docs)

len(documentos)

## separar em chunks 

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documentos)

len(chunks)

# Enriquecer metadados

for chunk in chunks:

    # Normaliza o texto para facilitar as verificações
    texto = chunk.page_content.lower()

    # Identificação do medicamento
    if "identificação do medicamento" in texto or "composição" in texto:
        chunk.metadata["categoria"] = "identificacao"

    # Indicações terapêuticas
    elif "indicação" in texto or "para que este medicamento é indicado" in texto:
        chunk.metadata["categoria"] = "indicacao"

    # Funcionamento do medicamento
    elif "como este medicamento funciona" in texto or "ação" in texto:
        chunk.metadata["categoria"] = "como_funciona"

    # Contraindicações
    elif "contraindicação" in texto or "quando não devo usar" in texto:
        chunk.metadata["categoria"] = "contraindicacao"

    # Advertências e precauções
    elif "advertência" in texto or "precaução" in texto or "o que devo saber antes de usar" in texto:
        chunk.metadata["categoria"] = "advertencias_precaucoes"

    # Interações medicamentosas
    elif "interação" in texto or "interações medicamentosas" in texto:
        chunk.metadata["categoria"] = "interacoes"

    # Posologia e modo de uso
    elif "dose" in texto or "posologia" in texto or "como devo usar" in texto:
        chunk.metadata["categoria"] = "posologia_modo_uso"

    # Reações adversas
    elif "reações adversas" in texto or "quais os males" in texto:
        chunk.metadata["categoria"] = "reacoes_adversas"

    # Armazenamento
    elif "onde, como e por quanto tempo posso guardar" in texto or "armazenar" in texto:
        chunk.metadata["categoria"] = "armazenamento"

    # Superdosagem
    elif "quantidade maior do que a indicada" in texto or "superdosagem" in texto:
        chunk.metadata["categoria"] = "superdosagem"

    # Conteúdo geral / administrativo
    else:
        chunk.metadata["categoria"] = "geral"


# selecionar um chunk aleatorio
chunk_aleatorios = random.sample(chunks,2)


# Embeddings

embeddings = OpenAIEmbeddings(
    model='text-embedding-3-small'
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embeddings=embeddings,
    persist_directory="./chroma_bulas"
)

retrivier = vectorstore.as_retriever(
    search_kwargs={'k':4}
)

llm = ChatOpenAI(
    model='gpt-4o-mini'
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type='stuff',
    retriever=retrivier,
    return_source_documents=True
)

pergunta_user = 'Qual e a posologia recomendada do paracetamol para adultos?'

resposta = qa_chain.invoke(
    {"query": pergunta_user}
)

print(f"Pergunta:\n{pergunta_user}")

# resposta
print(f'resposta agente\n{resposta["result"]}')
for i, doc in enumerate(resposta["source_documents"], start=1):
    print(f"--- trecho {i}---")
    print(f"Pagina: {doc.metadata.get('source', 'Documento desconhecido')}")
    print(f'Pagina: {doc.metadata.get('page', 'N/A')}')
    print('Conteudo:\n{doc.page_content}')

