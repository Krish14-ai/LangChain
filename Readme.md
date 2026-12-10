# LangChain Learning Repository

A collection of Python and notebook experiments for learning LangChain. The examples cover chat models, prompts, chains, RAG, embeddings, output parsing, vector stores, and retrievers.

> This is a learning workspace: some examples are complete demonstrations, while others are small experiments that may require a provider API key or a local model.

## Topics covered

- Chat models for Gemini, Anthropic, Hugging Face, and Ollama
- Prompt templates, chat history, and `MessagesPlaceholder`
- Sequential, parallel, and conditional chains
- LangChain runnables, including sequences, passthrough, and branching
- Text and document embeddings
- JSON, string, and Pydantic output parsing
- Document loaders and text splitters
- RAG retrievers and Chroma vector storage

## Repository layout

| Directory | Description |
| --- | --- |
| `ChatModels/` | Direct chat-model examples |
| `Prompts/` | Prompt templates, message handling, and Streamlit prompt applications |
| `messeges/` | Chat history and message-placeholder experiments |
| `Chains/` | Simple, parallel, multi-stage, and conditional chains |
| `Runnables/` | Runnable sequences, passthroughs, and branches |
| `EmbeddingModels/` | Gemini and Hugging Face embeddings, plus document similarity |
| `outputs/` | Structured-output and output-parser examples |
| `RAG/DocLoaders/` | Text, PDF, directory, CSV, and web document loaders |
| `RAG/Text Splitters/` | Length-, character-, document-, and semantic-based splitting |
| `RAG/VectorStores/` | Chroma and Ollama embedding experiments |
| `RAG/Retrivers/` | Wikipedia, vector, multi-query, and compression retrieval notebooks |

## Requirements

- Python 3.10 or later recommended
- A virtual environment
- Provider credentials for hosted models
- [Ollama](https://ollama.com/) for examples that use local chat or embedding models

Install the Python dependencies:

```powershell
python -m venv myenv
.\myenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Environment variables

Create a `.env` file in the repository root for hosted integrations. The scripts use `load_dotenv()`, so API keys should be added to this file rather than committed to source control.

```text
GOOGLE_API_KEY=your_gemini_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
HUGGINGFACEHUB_API_TOKEN=your_hugging_face_token
```

Environment variable names can vary by LangChain integration. Check the integration used by the script before running it.

For Ollama examples, install Ollama and pull the model used by the example:

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```


## Running examples

Run Python scripts from the repository root so relative paths resolve correctly:

```powershell
python ChatModels\chatmodel_gemini.py
python Chains\simple_chains.py
python EmbeddingModels\embeddings_huggingface.py
python RAG\DocLoaders\text_loader.py
```

Launch Streamlit applications with:

```powershell
streamlit run Prompts\chatbot.py
streamlit run Prompts\Prompts_ui.py
streamlit run RAG\Retrivers\mini_project.py
```

Jupyter notebooks can be opened directly in VS Code or with Jupyter:

```powershell
jupyter notebook
```

## Example workflows

### Chat and prompts

The `ChatModels/` and `Prompts/` directories demonstrate direct model calls, reusable prompt templates, role-based messages, and conversation state.

### Chains and runnables

The `Chains/` and `Runnables/` directories show how to compose model calls and parsers using operators and runnable components.

### Embeddings and document search

The `EmbeddingModels/` directory compares text through embeddings. The `RAG/` directory builds toward a complete retrieval workflow:

```text
Document loader -> text splitter -> embeddings -> vector store -> retriever -> LLM
```

## Notes

- Keep API keys in `.env`; the repository `.gitignore` excludes `.env` files.
- Ollama must be running for scripts that instantiate `ChatOllama` or `OllamaEmbeddings`.
- Model names and package APIs can change across LangChain releases. If an example fails, verify the installed package version and integration API.
- The `RAG/Books/` directory contains source PDFs used by several document-loader experiments.
