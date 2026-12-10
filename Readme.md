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


