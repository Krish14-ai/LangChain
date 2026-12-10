from langchain_community.retrievers import WikipediaRetriever
from langchain_ollama.chat_models import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
import streamlit as st


## Retriver 
retriever = WikipediaRetriever(top_k_results= 2, lang = 'en', doc_content_chars_max=1000,wiki_client=None)


st.title("Wikipedia Explorer")

st.header("Search and Summarize wikipedia docs")

topic = st.text_input("Enter the topic")
if st.button("submit") : 

    text = retriever.invoke(topic)

    model = ChatOllama(model = 'llama3.2:3b')
    parser = StrOutputParser()
    prompt = PromptTemplate(
        template= "explain this text in short : \n {text}",
        input_variables= ['text']
) 
    
    chain = prompt | model | parser 
    result = chain.invoke({'text' : text})
    
    st.text(result)