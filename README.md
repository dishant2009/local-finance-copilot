

# Local RAG with Ollama, Chroma, and ElevenLabs (Nvidia and Tesla PDFs)

A fully local Retrieval Augmented Generation pipeline that reads company PDFs, chunks and embeds them, creates two persistent Chroma collections, and answers questions through an Ollama LLM. Answers can be read aloud with ElevenLabs TTS. This repo shows a clean, reproducible version of the notebook project, with simple defaults and clear extension points.

> **Use case**: Ask grounded questions about Nvidia or Tesla reports. Get concise answers that cite retrieved context. Optionally save an audio narration of the answer. No external OpenAI keys required for the core RAG path, only for ElevenLabs TTS. This is not financial advice.

---

## Highlights

- Pure local RAG. Ollama for both LLM and, optionally, embeddings.
- Two separate knowledge bases, one for Nvidia and one for Tesla.
- Persistent Chroma collections so you do not have to reindex on each run.
- History aware retrieval and multi query retrieval for better recall.
- ElevenLabs TTS, stream or save MP3 for any answer.
- Works on macOS, Linux, and Windows. Colab friendly, but local paths are preferred.

---

## Project Structure

```
.
├─ data/
│  └─ pdfs/                     # Put PDFs here, for example Nvidia_2024_Q2.pdf, Tesla_2024_Q2.pdf
├─ artifacts/
│  ├─ chroma/
│  │  ├─ nvidia/                # Chroma persistent storage for Nvidia collection
│  │  └─ tesla/                 # Chroma persistent storage for Tesla collection
│  └─ audio/                    # Saved ElevenLabs MP3s
├─ src/
│  ├─ ingest.py                 # Load and chunk PDFs
│  ├─ index.py                  # Build Chroma collections
│  ├─ retrievers.py             # Base, multi query, and history aware retrievers
│  ├─ rag_chain.py              # Prompt, chain wiring, and chat helpers
│  ├─ tts.py                    # ElevenLabs TTS helpers
│  └─ cli.py                    # Simple CLI to ask questions and pick a collection
├─ .env.example                 # ELEVEN_API_KEY and optional OLLAMA_HOST
├─ requirements.txt
└─ README.md
```

You can keep everything in a single notebook if you prefer. The code is organized so it is easy to lift into scripts.

---

## Requirements

- **Python 3.10+**
- **Ollama** installed and running locally  
  https://ollama.com
- Pull at least one model
  ```bash
  ollama pull llama3
  ```
  Optional local embedding model
  ```bash
  ollama pull nomic-embed-text
  ```
- **Chroma** vector database runs in process, no extra service
- **ElevenLabs** account and API key only if you want TTS

Install Python deps:
```bash
pip install -r requirements.txt
```

Suggested `requirements.txt`:
```txt
langchain>=0.2.14
langchain-community>=0.2.12
langchain-text-splitters>=0.2.2
chromadb>=0.5.5
pdfplumber>=0.11.4
pydantic>=2.8.0
fastembed>=0.3.4
requests>=2.31.0
elevenlabs>=1.6.0
python-dotenv>=1.0.1
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill values as needed.

```
ELEVEN_API_KEY=your_eleven_labs_key   # only needed for TTS
OLLAMA_HOST=http://localhost:11434    # default is fine, override if remote
```

---

## Data Ingest and Chunking

We read PDFs from `data/pdfs`, then split into overlapping chunks.

```python
from pathlib import Path
import os
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_DIR = Path("data/pdfs")
splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=80)

nvidia_pages, tesla_pages = [], []
for pdf in os.listdir(DATA_DIR):
    if not pdf.lower().endswith(".pdf"): 
        continue
    pages = PDFPlumberLoader(str(DATA_DIR / pdf)).load_and_split()
    if pdf.upper().startswith("NVIDIA"):
        nvidia_pages.extend(pages)
    elif pdf.upper().startswith("TESLA"):
        tesla_pages.extend(pages)

nvidia_chunks = splitter.split_documents(nvidia_pages)
tesla_chunks  = splitter.split_documents(tesla_pages)
```

**Tip**: Keep vendor naming consistent, for example `NVIDIA_2025_Q1.pdf`, `TESLA_IR_2025.pdf`.

---

## Embeddings

Pick one stack for a collection and stay consistent, do not mix. Two good options:

**A. FastEmbed, fast and zero setup**

```python
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
emb = FastEmbedEmbeddings()
```

**B. Ollama embeddings, fully local via nomic-embed-text**

```python
from langchain_community.embeddings import OllamaEmbeddings
emb = OllamaEmbeddings(model="nomic-embed-text")
```

---

## Vector Store, separate collections

We store Nvidia and Tesla in two persistent Chroma collections.

```python
from langchain_community.vectorstores import Chroma

VDB_DIR = Path("artifacts/chroma")
VDB_DIR.mkdir(parents=True, exist_ok=True)

nvidia_vs = Chroma.from_documents(
    documents=nvidia_chunks,
    embedding=emb,
    persist_directory=str(VDB_DIR / "nvidia"),
    collection_name="nvidia-local-rag",
)
tesla_vs = Chroma.from_documents(
    documents=tesla_chunks,
    embedding=emb,
    persist_directory=str(VDB_DIR / "tesla"),
    collection_name="tesla-local-rag",
)
nvidia_vs.persist()
tesla_vs.persist()
```

**Gotcha**: Pass an embedding function object to `embedding=...`. Do not pass raw vectors. Chroma will call the embedding function internally.

---

## LLM and Base Retriever

We use Ollama with `llama3`. You can swap in `llama3:8b` or another model you pulled.

```python
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

llm = ChatOllama(model="llama3")

RAG_PROMPT = ChatPromptTemplate.from_template(
    "Answer the question based ONLY on the following context.\n"
    "{context}\n\n"
    "Question: {question}\n"
    "Cite the key facts you used."
)

retriever = nvidia_vs.as_retriever(search_kwargs={"k": 4})

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
print(chain.invoke("What are Nvidia's main revenue drivers this fiscal year?"))
```

To switch to Tesla, set `retriever = tesla_vs.as_retriever(...)`.

---

## Multi Query Retriever

Rewrite the user query a few different ways to improve recall.

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.prompts import PromptTemplate

QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template=(
        "Generate 5 diverse rewrites of the user question to retrieve the most relevant passages.\n"
        "Return each on a new line.\n\nQuestion: {question}"
    ),
)
mq_retriever = MultiQueryRetriever.from_llm(
    retriever=nvidia_vs.as_retriever(),
    llm=llm,
    prompt=QUERY_PROMPT
)
mq_chain = (
    {"context": mq_retriever, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
)
```

---

## History Aware Retrieval

Use conversation history to form a sharper search query.

```python
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import MessagesPlaceholder

hist_prompt = ChatPromptTemplate.from_messages(
    [
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        ("human", "Given the conversation, propose a focused search query."),
    ]
)

history_aware = create_history_aware_retriever(llm, nvidia_vs.as_retriever(), hist_prompt)

chat_history = []
question = {"input": "Compare latest revenue guidance to last quarter"}
answer = (
    {"context": history_aware, "question": RunnablePassthrough()}
    | RAG_PROMPT
    | llm
    | StrOutputParser()
).invoke(question)
print(answer)
```

---

## ElevenLabs Text to Speech

This is optional. Set `ELEVEN_API_KEY` to enable TTS.

```python
import os
from pathlib import Path
from elevenlabs.client import ElevenLabs

AUDIO_DIR = Path("artifacts/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

client = ElevenLabs(api_key=os.getenv("ELEVEN_API_KEY"))
resp = client.text_to_speech.convert(
    voice_id="Rachel",
    output_format="mp3_22050_32",
    text="Here is a summary about Nvidia's revenue drivers.",
    model_id="eleven_turbo_v2",
)

out = AUDIO_DIR / "nvidia_summary.mp3"
with open(out, "wb") as f:
    for chunk in resp:
        f.write(chunk)
print(f"Saved {out}")
```

---

## Command Line Usage

A simple CLI flow is included in `src/cli.py`. Example:

```bash
# Nvidia collection
python -m src.cli --kb nvidia --q "List key growth drivers mentioned in the latest report"
# Tesla collection
python -m src.cli --kb tesla --q "How did margins change versus last quarter"
# Save audio
python -m src.cli --kb nvidia --q "Give me a 5 sentence summary of gaming revenue" --tts
```

**Tip**: Start with the base retriever. Turn on multi query or history aware only if recall looks weak.

---

## Quality Tips

- Keep one embedding model per collection. Do not mix FastEmbed and Ollama embeddings in the same Chroma collection.
- Use consistent chunking. Large financial PDFs often work well with 800 to 1200 token chunks and 50 to 100 overlap.
- Ground the answer tightly to retrieved text. Ask the model to cite facts.
- Add a short disclaimer for anything that could be interpreted as advice.
- Cache model and collection names in logs so you can reproduce runs.

---

## Troubleshooting

- **Chroma throws errors about embeddings**  
  You likely passed a list of vectors instead of an embedding function. Pass `embedding=emb`, not precomputed vectors.
- **Colab paths break locally**  
  Use `Path("data/pdfs")` and `Path("artifacts/chroma")` everywhere. Avoid hardcoded `/content/...` paths.
- **No results retrieved**  
  Check that your PDFs are actually under `data/pdfs`, and spelled with the correct vendor prefix. Try a bigger `k` or multi query retrieval.
- **Ollama connection refused**  
  Make sure `ollama serve` is running. Set `OLLAMA_HOST` in `.env` if it is remote.
- **TTS fails**  
  Ensure `ELEVEN_API_KEY` is set and the voice id exists for your account.

---

## Roadmap

- Add evaluation with RAGAS or a small QA set.
- Add source highlighting in answers.
- Add simple web UI with FastAPI and a single page frontend.
- Extend to more tickers by adding folders under `data/pdfs`.

---

## Acknowledgments

- LangChain community packages for loaders, embeddings, retrievers, and chains.
- Chroma for a fast, developer friendly vector store.
- Ollama for local LLMs and embeddings.
- ElevenLabs for high quality TTS.

---

## License

MIT, see LICENSE.
