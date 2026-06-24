import streamlit as st
import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

load_dotenv()

st.set_page_config(page_title="Tech Support RAG Bot", page_icon="💻", layout="wide")
st.title("💻 Technical Documentation Assistant")
st.caption("A production-grade context-isolated conversational RAG platform.")

@st.cache_resource
def instantiate_cached_engine():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.load_local("./faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

    rephrase_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given a chat history and the latest user question, formulate a standalone question which can be understood without the chat history."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, rephrase_prompt)

    qa_system_prompt = (
        "You are an expert technical domain-support assistant. Answer queries using ONLY the retrieved context fragments below.\n"
        "If the information is not explicitly present, respond EXACTLY with: 'I don’t have enough information in the provided documents.'\n"
        "Always cite source file titles dynamically.\n\n"
        "Retrieved Context:\n{context}"
    )
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    return create_retrieval_chain(history_aware_retriever, create_stuff_documents_chain(llm, qa_prompt))

# Main Initialization Logic Check
if not os.path.exists("./faiss_index"):
    st.error("Missing local vector storage index structure. Run Ingestion.ipynb pipeline first.")
    st.stop()

rag_chain = instantiate_cached_engine()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display entire chat history timeline
for msg in st.session_state.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

# Handle current conversational interaction turn
if query := st.chat_input("Enter documentation lookup request..."):
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching local indices and evaluating context verification..."):
            result = rag_chain.invoke({
                "input": query,
                "chat_history": st.session_state.chat_history
            })

            output_answer = result["answer"]
            st.markdown(output_answer)

            # Bonus: Reference Source Citations Expansion Block
            if "context" in result and result["context"]:
                with st.expander("🔍 Verifiable Source Documentation Snippets"):
                    for idx, doc in enumerate(result["context"]):
                        source_name = os.path.basename(doc.metadata.get('source', 'Unknown Manual'))
                        st.markdown(f"**Chunk Reference [{idx + 1}]** — Source File: `{source_name}`")
                        st.caption(f"_{doc.page_content[:250]}..._")

    # Append to active state storage parameters
    st.session_state.chat_history.append(HumanMessage(content=query))
    st.session_state.chat_history.append(AIMessage(content=output_answer))
