

\# 🤖 Multi-Agent Customer Support System



A Multi-Agent AI Customer Support application built using \*\*CrewAI, Streamlit, OpenAI, FAISS, LangChain, and Serper Web Search\*\*.



The application uses three specialized AI agents working sequentially to answer customer questions using internal knowledge base information and web research, then automatically saves the interaction into a text file.



\## 🚀 Project Overview



This project demonstrates how multiple AI agents can collaborate to automate a customer support workflow.



The system uses:



1\. \*\*Customer Support Assistant\*\* – Searches the internal knowledge base using RAG and FAISS to provide relevant answers.

2\. \*\*Web Search Assistant\*\* – Uses SerperDevTool to research the customer's question and provide additional information from the web.

3\. \*\*Customer Support Entry Agent\*\* – Collects the customer question and both agent responses and saves them into `answers.txt`.



The application displays the customer question and the two AI-generated answers through a simple Streamlit interface.



\## 🏗️ Workflow Architecture



```text

&#x20;            Customer Question

&#x20;                    |

&#x20;                    v

&#x20;            Streamlit Interface

&#x20;                    |

&#x20;                    v

&#x20;         CrewAI Sequential Workflow

&#x20;                    |

&#x20;         +----------+----------+

&#x20;         |                     |

&#x20;         v                     |

&#x20; Agent 1: Customer             |

&#x20; Support Assistant             |

&#x20;         |                     |

&#x20;         v                     |

&#x20;   FAISS Vector DB              |

&#x20;   Knowledge Base               |

&#x20;         |                     |

&#x20;         v                     |

&#x20;   Internal Answer              |

&#x20;                               |

&#x20;                               v

&#x20;                   Agent 2: Web Search

&#x20;                        Assistant

&#x20;                               |

&#x20;                               v

&#x20;                      Serper Web Search

&#x20;                               |

&#x20;                               v

&#x20;                        Web Answer

&#x20;                               |

&#x20;                               v

&#x20;                Agent 3: Entry Agent

&#x20;                               |

&#x20;                               v

&#x20;                    Save to answers.txt

&#x20;                               |

&#x20;                               v

&#x20;                   Display Two Answers

&#x20;                      in Streamlit

```



\## 🛠️ Technologies Used



| Technology | Purpose |

|---|---|

| Python | Core programming language |

| CrewAI | Multi-agent orchestration |

| Streamlit | Web application interface |

| OpenAI GPT-4o-mini | AI language model |

| OpenAI Embeddings | Text embedding generation |

| LangChain | Document loading and text splitting |

| FAISS | Vector database for RAG |

| Serper API | Web search integration |

| Python-dotenv | Environment variable management |



\## 📂 Project Structure



```text

Multi-Agent Customer Support/

│

├── app.py

├── .env

├── .gitignore

├── README.md

├── answers.txt

│

├── knowledge\_base/

│   └── customer\_support.txt

│

└── venv312/

```



\*\*Note:\*\* `.env`, `venv312/`, and generated runtime files should not be uploaded to GitHub.



\## ⚙️ Installation and Setup



\### 1. Clone the Repository



```bash

git clone <your-github-repository-url>

```



Navigate to the project folder:



```bash

cd Multi-Agent-Customer-Support

```



\### 2. Create a Virtual Environment



```bash

python -m venv venv312

```



Activate it on Windows CMD:



```cmd

venv312\\Scripts\\activate

```



\### 3. Install Dependencies



```bash

pip install crewai==1.15.47 streamlit==1.67.0 crewai-tools langchain-community langchain-text-splitters langchain-openai faiss-cpu python-dotenv

```



\### 4. Configure API Keys



Create a `.env` file in the project root directory.



Add your API keys:



```env

OPENAI\_API\_KEY=your\_openai\_api\_key

SERPER\_API\_KEY=your\_serper\_api\_key

```



Never upload your actual API keys to GitHub.



\### 5. Run the Application



```cmd

streamlit run app.py

```



The application will open in your browser.



\## 📚 Knowledge Base and RAG



The project uses a local text-based knowledge base stored inside the `knowledge\_base` folder.



The implementation includes:



\- `DirectoryLoader` and `TextLoader` for loading documents.

\- `RecursiveCharacterTextSplitter` for splitting text into smaller chunks.

\- `OpenAIEmbeddings` for generating embeddings.

\- `FAISS` for storing and retrieving relevant document chunks.

\- A custom CrewAI tool for searching the knowledge base.



This allows the first agent to retrieve relevant information before generating a customer support answer.



\## 🔄 Multi-Agent Execution



The CrewAI workflow uses `Process.sequential`, ensuring that the three agents execute in the required order.



\*\*Agent 1 – Customer Support Assistant\*\*

\- Uses internal knowledge base information.

\- Retrieves relevant content through FAISS.

\- Generates an initial customer support response.



\*\*Agent 2 – Web Search Assistant\*\*

\- Uses SerperDevTool.

\- Searches the web for relevant information.

\- Generates an independent response.



\*\*Agent 3 – Customer Support Entry Agent\*\*

\- Receives the customer question and previous agent outputs.

\- Saves the complete interaction into `answers.txt`.

\- Maintains a timestamp for each saved record.



\## 💻 Application Features



\- Simple Streamlit interface.

\- Three specialized AI agents.

\- Sequential agent execution.

\- Retrieval-Augmented Generation (RAG).

\- FAISS vector database integration.

\- Real-time web search integration.

\- Automatic customer interaction logging.

\- Secure API key management using `.env`.



\## 📄 Output



The Streamlit application displays:



1\. Customer Question

2\. Assistant Answer

3\. Web Search Assistant Answer



The complete interaction is automatically saved in `answers.txt` for future reference.



\## 🔐 Security



\- API keys are stored in environment variables.

\- `.env` is excluded from GitHub using `.gitignore`.

\- Virtual environment files are excluded from version control.



\## 🎯 Learning Outcomes



Through this assignment, I gained practical experience in:



\- Building multi-agent AI applications using CrewAI.

\- Understanding sequential agent orchestration.

\- Implementing RAG with LangChain and FAISS.

\- Creating custom Python tools for AI agents.

\- Integrating external web search using Serper.

\- Connecting AI workflows with Streamlit.

\- Managing environment variables and API credentials.

\- Automating data collection and saving AI-generated responses.



\## 🚀 Future Improvements



\- Add conversation history.

\- Support PDF and multiple document uploads.

\- Integrate customer ticket management.

\- Add human approval before sending responses.

\- Store customer interactions in a database.

\- Improve response evaluation and accuracy.



\---



\*\*Built as part of my Generative AI learning journey.\*\*



Learning by building, solving challenges, and continuously improving! 🚀



