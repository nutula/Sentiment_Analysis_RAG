import streamlit as st
import os
import time
from typing import List, Dict, Any

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.passthrough import RunnablePassthrough

RAG_CONTEXT_DOC = [
    Document(page_content="""The primary sentiment categories for customer feedback are: 
    Positive (e.g., 'Love it', 'Great work', 'Fantastic'), 
    Negative (e.g., 'Terrible experience', 'Very slow', 'Unacceptable'), 
    and Neutral (e.g., 'It works', 'Okay job', 'No strong feelings'). 
    Sentiment analysis requires considering context, sarcasm, and domain-specific vocabulary.""",metadata={"source": "Sentiment_Guidebook_v1"}),
    
    Document(page_content="""A successful comment summary should be concise (max 3 sentences) 
    and include a clear statement of the overall sentiment (e.g., 'Overall Sentiment: Positive'). 
    Avoid flowery language and stick to facts mentioned in the comment.""", 
    metadata={"source": "Summarization_Best_Practices"}),

    Document(page_content="""Comments referencing competitor products, political opinions, or personal attacks 
    are considered out-of-scope for product sentiment analysis and should be flagged as 'NON-RELEVANT'.""", 
    metadata={"source": "Guardrail_Policy"}),

]

@st.cache_resource
def get_embeddings():
    """Initializes the embedding model."""
    try:
        return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    except Exception as e:
        st.error(f"Error loading embeddings model: {e}")
        return None

@st.cache_resource
def setup_rag_chain(temperature: float):
    """Initializes the embedding model, vector store, and LangChain RAG pipeline."""
    st.write("Initializing RAG components...")

    #1 Embeddings: Using a common open-source embedding model
    embeddings = get_embeddings()
    if embeddings is None:
        return None
    
    #2 Vector Store: FAISS index creation
    vectorstore = FAISS.from_documents(RAG_CONTEXT_DOC, embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

    #3 LLM Placeholder/Mock
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="llama3.2:1b", temperature=temperature)

    #Using a simple function to mock the LLM response for instance runnability
    def ChatOllama(input_dict: Dict[str, Any]) -> str:
        """Mocks the LLM response using simple string manipulation based on context."""
        context = input_dict['context']
        question = input_dict['question']

        #Simulate LLM thinking and adhering to the prompt using the context
        if "Positive" in context and "negative" not in question.lower():
            sentiment = "Postive"
            summary_text = "This comment expresses high satisfaction, summarizing the core benifits they mentioned."
        elif "Negative" in context and "disapponted" in question.lower():
            sentiment = "Negative"
            summary_text = "The user is highly dissatisfied and reported a major bug/issue."
        else:
            sentiment = "Neutral"
            summary_text = "The comment is general, providing no actionable feedback."

        time.sleep(1)  # Simulate processing time
        return f"Summary: {summary_text}\nOverall Sentiment: {sentiment}"
    
    #4 Prompt Template
    template = """You are an expert sentiment analysis and summarization assistant. 
    Your task is to analyze the user's COMMENT and, referencing the CONTEXT below, 
    provide a concise summary and a single sentiment label.

    - **CRITICAL**: The final output must be exactly two lines: 
      1. A summary (max 3 sentences).
      2. The final determined sentiment.
    - Use the retrieved CONTEXT to ensure your summary and sentiment aligns with best practices.
    
    CONTEXT:
    ---
    {context}
    ---
    
    COMMENT to Analyze: {question}
    
    Summary:
    Overall Sentiment: 
    """

    prompt = ChatPromptTemplate.from_template(template)

    #5 RAG chain construction (Input: user_comment -> Context Retrieval -> Prompt -> LLM/Mock)
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm 
        | StrOutputParser()
    )

    return rag_chain

def format_docs(docs: List[Document]) -> str:
    """Formats retrieved documents into a single string for the prompt context."""
    return "\n\n".join([d.page_content for d in docs])

# ----- Guardrails -----

def input_guardrail(comment: str) -> bool:
    """
    Input Guardrail: Checks the user's comment for potential non-compliance (e.g., policy violation).
    Returns True if safe, False if unsafe.
    """
    if len(comment.strip()) < 10:
        st.error("Input Guardrail Triggered: Comment is too short. Please provide meaningful feedback.")
        return False
    
    forbidden_keywords = ["political debate", "personal attack", "illegal content"]
    if any(keyword in comment.lower() for keyword in forbidden_keywords):
        st.error("Input Guardrail Triggered: Comment contains prohibited content.")
        return False
    return True

def output_guardrail(response_text: str) -> str:
    """
    Output Guardrail: Checks the LLM's final response for policy adherence.
    Returns the response or a failure message.
    """

    #Check if the response failed to follow the required format
    if "overall sentiment" not in response_text.lower():
        return "Output Guardrail Triggered: The response did not follow the required format."
    
    #Check for policy violation language in output
    if "non-relevant" in response_text.lower():
        #Policy: If the output explicity states non-relevance, simplify the output
        return "Output Guardrail: Non-Relevant Comment. System determined input was out of scope."

    return response_text

# ----- Streamlit App -----

st.set_page_config(page_title="Local RAG Sentiment Summarizer", layout="wide")
st.title("Sentiment Analysis")
st.markdown("A practice project using LangChain, Streamlit, and local components (`all-MiniLM-L6-v2` embeddings, FAISS vector store).")
st.header("Configuration & Parameters")

temperature = st.slider(
    "Temperature (Model Creativity)", 
    min_value=0.0, 
    max_value=1.0, 
    value=0.3, 
    step=0.05,
    help="Controls the randomness of the model's output. Lower values make it more deterministic."
)

#Parameter: Retrieval K (Number of chunks to retrieve)
retrieval_k = st.number_input(
    "Retrieval K (Number of Context Chunks)",
    min_value=1,
    max_value=5,
    value=2,
    step=1,
    help="How many relevant documents (chunks of context) the RAG system retrieves from the vector store."
)

# --- Explanation of FastAPI Integration ---
st.markdown("""
<details>
<summary><b>Where would FastAPI fit in?</b></summary>
<div style='padding: 10px; border-left: 3px solid #6366f1; background-color: #f7f7ff;'>
    In a production application, the RAG logic (embedding, vector search, LLM chain) would be hosted
    on a **FastAPI server**. This server would expose an endpoint (e.g., <code>/analyze_sentiment</code>). 
    The Streamlit UI would then make a simple <code>POST</code> request to this FastAPI endpoint, 
    decoupling the frontend from the heavy, complex backend components.
</div>
</details>
""", unsafe_allow_html=True)


st.header("Comment Analysis")

user_comment = st.text_area(
    "Enter a customer comment to summarize and analyze:",
    "The new update is unbelievably slow; it takes five minutes just to load the dashboard. This is a terrible user experience.",
    height=150
)

# Initialize the RAG chain (it's memoized with @st.cache_resource)
rag_chain = setup_rag_chain(temperature)

if rag_chain:
    if st.button("Analyze Comment"):
        with st.spinner("Running RAG chain..."):

            #1 Input Guardrail Check
            if not input_guardrail(user_comment):
                st.stop()

            start_time = time.time()

            try :
                #2. Invoke the RAG chain
                # we pass the comment as the 'question' input
                rag_response = rag_chain.invoke(user_comment, config={'configurable': {'k':retrieval_k}})

                # output from guardrail check
                final_response = output_guardrail(rag_response)

                end_time = time.time()

                #3. Display Results
                st.subheader("Analysis Result")
                st.info(final_response)
                #re-run the retriever to show retrieved docs
                embeddings = get_embeddings()
                vectorstore_temp = FAISS.from_documents(RAG_CONTEXT_DOC, embeddings)
                retriever_temp = vectorstore_temp.as_retriever(search_kwargs={"k": retrieval_k})
                st.markdown(f"**Temperature used:** `{temperature}`")
                st.subheader("Retrieved Context Documents")
                st.markdown("*(Simulating retrieval for a conceptual RAG flow...)*")
                
                #re-run the retriever to show retrieved docs
                vectorstore_temp = FAISS.from_documents(RAG_CONTEXT_DOC, embeddings)
                retriever_temp = vectorstore_temp.as_retriever(search_kwargs={"k": retrieval_k})
                retrieved_docs = retriever_temp.invoke(user_comment)

                for i, doc in enumerate(retrieved_docs):
                    st.text_area(
                        f"Chunk {i+1} from {doc.metadata['source']}",
                        doc.page_content,
                        height=100
                    )
            except Exception as e:
                st.error(f"Error during RAG chain execution: {e}")

# Concluding Notes and Next Steps
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    1.  **Integrate a Real LLM:** Replace the `mock_llm_chain` with a `ChatOllama` or `HuggingFacePipeline` instance 
        to make the generation step real. This is where the `temperature` parameter will take effect.
    2.  **Externalize RAG Data:** Load real data (e.g., a `.csv` of customer comments) and use `RecursiveCharacterTextSplitter` 
# Ensure the embeddings are initialized early
get_embeddings()
setup_rag_chain(0.2)
        and update this Streamlit app to call that API.
    """
)
st.markdown("---")
st.caption("RAG Architecture Demonstration Project - Designed for Local Learning")

# Ensure the embeddings are initialized early
setup_rag_chain(0.2)
