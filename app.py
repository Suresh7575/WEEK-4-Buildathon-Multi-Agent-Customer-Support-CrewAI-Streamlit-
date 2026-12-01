
import os
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Crew, Task, Process, LLM
from crewai.tools import tool
from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource
from crewai_tools import SerperDevTool

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# 1. ENVIRONMENT CONFIGURATION
# ==========================================

load_dotenv(override=True)

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"
ANSWERS_FILE = BASE_DIR / "answers.txt"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

VECTOR_DB = None


# ==========================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-Agent Customer Support",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Multi-Agent Customer Support")
st.caption("Powered by CrewAI, FAISS, OpenAI and Web Search")

st.divider()


# ==========================================
# 3. BUILD FAISS VECTOR DATABASE
# ==========================================

@st.cache_resource
def build_vector_db():

    if not KNOWLEDGE_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge base folder not found: {KNOWLEDGE_DIR}"
        )

    loader = DirectoryLoader(
        str(KNOWLEDGE_DIR),
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )

    documents = loader.load()

    if not documents:
        raise ValueError(
            "No .txt documents found in the knowledge_base folder."
        )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the documents.")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY
    )

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_db


# ==========================================
# 4. CUSTOMER KNOWLEDGE BASE SEARCH TOOL
# ==========================================

@tool("Customer Support Knowledge Base Search")
def search_customer_knowledge(query: str) -> str:
    """Search the customer support knowledge base for relevant information."""

    global VECTOR_DB

    if VECTOR_DB is None:
        return "Knowledge base is not available."

    results = VECTOR_DB.similarity_search(
        query,
        k=3
    )

    if not results:
        return "No relevant information found in the knowledge base."

    output = []

    for index, document in enumerate(results, start=1):
        output.append(
            f"Information {index}:\n{document.page_content}"
        )

    return "\n\n".join(output)


# ==========================================
# 5. SAVE CUSTOMER SUPPORT RECORD TOOL
# ==========================================

@tool("Save Customer Support Record")
def save_customer_record(record: str) -> str:
    """Save the customer question and both assistant answers into answers.txt."""

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(
        ANSWERS_FILE,
        "a",
        encoding="utf-8"
    ) as file:

        file.write("\n" + "=" * 70 + "\n")
        file.write(f"Timestamp: {timestamp}\n")
        file.write(record)
        file.write("\n" + "=" * 70 + "\n")

    return "Customer support record saved successfully."


# ==========================================
# 6. CREATE THREE CREWAI AGENTS
# ==========================================

def create_support_crew(knowledge_text):

    llm = LLM(
        model="openai/gpt-4o-mini",
        temperature=0.2
    )

    # CrewAI knowledge source
    Knowledge = StringKnowledgeSource(
        content=knowledge_text
    )

    # --------------------------------------
    # AGENT 1: CUSTOMER SUPPORT ASSISTANT
    # --------------------------------------

    assistant_agent = Agent(
        role="Customer Support Assistant",

        goal=(
            "Provide accurate and helpful customer support answers "
            "using the internal knowledge base and available information."
        ),

        backstory=(
            "You are an experienced customer support assistant. "
            "You understand customer questions and provide clear, "
            "professional and helpful responses."
        ),

        llm=llm,

        tools=[
            search_customer_knowledge
        ],

        knowledge_sources=[
            Knowledge
        ],

        memory=True,

        verbose=True,

        allow_delegation=False
    )

    # --------------------------------------
    # AGENT 2: WEB SEARCH ASSISTANT
    # --------------------------------------

    web_search_agent = Agent(
        role="Web Search Assistant",

        goal=(
            "Research the customer's question using web search "
            "and provide relevant, updated information."
        ),

        backstory=(
            "You are a web research specialist. "
            "You use reliable online information to support "
            "customer questions with relevant findings."
        ),

        llm=llm,

        tools=[
            SerperDevTool()
        ],

        verbose=True,

        allow_delegation=False
    )

    # --------------------------------------
    # AGENT 3: CUSTOMER SUPPORT ENTRY AGENT
    # --------------------------------------

    entry_agent = Agent(
        role="Customer Support Entry Agent",

        goal=(
            "Collect the customer question and the answers from "
            "the previous two agents, then save them into a text file."
        ),

        backstory=(
            "You are responsible for maintaining customer support "
            "records. You carefully preserve the original question "
            "and both agent responses."
        ),

        llm=llm,

        tools=[
            save_customer_record
        ],

        verbose=True,

        allow_delegation=False
    )


    # ==========================================
    # 7. CREATE THREE SEQUENTIAL TASKS
    # ==========================================

    # Task 1: Internal knowledge base answer

    assistant_task = Task(
        description=(
            "Answer the following customer question:\n\n"
            "{query}\n\n"

            "Use the internal customer support knowledge base "
            "and the Customer Support Knowledge Base Search tool.\n\n"

            "Provide a clear, accurate and helpful answer. "
            "If the knowledge base does not contain the answer, "
            "clearly mention that the information is not available."
        ),

        expected_output=(
            "A clear and professional customer support answer "
            "based on the internal knowledge base."
        ),

        agent=assistant_agent
    )


    # Task 2: Web search answer

    web_task = Task(
        description=(
            "Research the following customer question using web search:\n\n"
            "{query}\n\n"

            "Use the Serper web search tool to find relevant information. "
            "Provide a separate answer based on your web research.\n\n"

            "Do not simply repeat the first agent's answer. "
            "Present useful findings clearly and professionally."
        ),

        expected_output=(
            "A separate customer support answer containing relevant "
            "web research findings."
        ),

        agent=web_search_agent
    )


    # Task 3: Save the question and both answers

    entry_task = Task(
        description=(
            "Save the complete customer support interaction.\n\n"

            "Customer Question:\n"
            "{query}\n\n"

            "Include the complete output from the Customer Support "
            "Assistant task and the Web Search Assistant task.\n\n"

            "Use the Save Customer Support Record tool to save "
            "the customer question and both answers into answers.txt.\n\n"

            "Do not modify or rewrite the original answers. "
            "Confirm when the record has been saved."
        ),

        expected_output=(
            "Confirmation that the customer question and both "
            "agent answers have been saved successfully."
        ),

        agent=entry_agent,

        context=[
            assistant_task,
            web_task
        ]
    )


    # ==========================================
    # 8. CREATE SEQUENTIAL CREW
    # ==========================================

    support_crew = Crew(
        agents=[
            assistant_agent,
            web_search_agent,
            entry_agent
        ],

        tasks=[
            assistant_task,
            web_task,
            entry_task
        ],

        process=Process.sequential,

        memory=True,

        verbose=True
    )

    return support_crew


# ==========================================
# 9. STREAMLIT CUSTOMER QUESTION FORM
# ==========================================

with st.form("customer_support_form"):

    user_query = st.text_area(
        "Enter your customer support question:",
        placeholder="Example: How can I reset my password?",
        height=120
    )

    submit_button = st.form_submit_button(
        "Generate Support Answers",
        use_container_width=True
    )


# ==========================================
# 10. EXECUTE THE CREW AND DISPLAY RESULTS
# ==========================================

if submit_button:

    if not user_query.strip():

        st.warning("Please enter a customer support question.")

    elif not OPENAI_API_KEY or not SERPER_API_KEY:

        st.error(
            "API keys are missing. Please check your .env file."
        )

    else:

        try:

            # Build the FAISS vector database

            with st.spinner("Loading customer support knowledge base..."):

                VECTOR_DB = build_vector_db()


            # Load knowledge base content for CrewAI

            knowledge_files = list(
                KNOWLEDGE_DIR.glob("*.txt")
            )

            knowledge_text = ""

            for file_path in knowledge_files:

                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    knowledge_text += file.read() + "\n\n"


            if not knowledge_text.strip():

                raise ValueError(
                    "Customer support knowledge base is empty."
                )


            # Create the CrewAI workflow

            with st.spinner(
                "Three AI agents are processing your question..."
            ):

                support_crew = create_support_crew(
                    knowledge_text
                )

                crew_result = support_crew.kickoff(
                    inputs={
                        "query": user_query.strip()
                    }
                )


            # Extract answers from the first two tasks

            assistant_answer = (
                crew_result.tasks_output[0].raw
            )

            web_answer = (
                crew_result.tasks_output[1].raw
            )


            # ==========================================
            # DISPLAY ONLY CUSTOMER QUESTION AND ANSWERS
            # ==========================================

            st.success(
                "Customer support response generated successfully!"
            )

            st.divider()

            st.subheader("💬 Your Question")

            st.info(
                user_query.strip()
            )

            st.divider()

            st.subheader("🤖 Assistant Answer")

            st.markdown(
                assistant_answer
            )

            st.divider()

            st.subheader("🌐 Web Search Assistant Answer")

            st.markdown(
                web_answer
            )

        except Exception as e:

            st.error(
                f"An error occurred while executing the workflow: {e}"
            )

            st.exception(e)
