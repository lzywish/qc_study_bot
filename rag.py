# rag.py
# Setup for a RAG (Retrieval-Augmented Generation) knowledge base built from
# LangChain documentation pages. RAG = look up relevant text first, then give
# it to the model alongside the question so it answers from real sources.

import requests  # third-party library for downloading web pages (HTTP GET/POST)

from langchain_core.documents import Document                         # a chunk of text + metadata (e.g. its source URL)
from langchain_core.vectorstores import InMemoryVectorStore           # stores embeddings in RAM and finds similar ones
from langchain_ollama import OllamaEmbeddings                         # turns text into vectors using a local Ollama model
from langchain_text_splitters import RecursiveCharacterTextSplitter   # cuts long text into smaller overlapping chunks

# BUG FIX: this used `OpenAIEmbeddings`, which needs an OPENAI_API_KEY and a paid
# OpenAI account, while the rest of the project runs locally on Ollama.
# Switched to OllamaEmbeddings so everything stays local. You need an embedding
# model pulled first:   ollama pull nomic-embed-text
EMBEDDING_MODEL = "nomic-embed-text"

# Root URL of the docs site. Each path below gets joined onto this.
DOCS_BASE = "https://docs.langchain.com"

# Curated LangChain OSS pages for this tutorial. Expand this list or parse
# URLs from https://docs.langchain.com/llms.txt to index more of the site.
# A list is written with square brackets; each item is separated by a comma.
# A trailing comma after the last item is allowed and makes adding items easier.
DOC_PATHS = [
    "oss/python/langchain/agents",
    "oss/python/deepagents/rag",
    "oss/python/langchain/tools",
    "oss/python/langchain/models",
    "oss/python/deepagents/retrieval",
    "oss/python/langchain/knowledge-base",
    "oss/python/langchain/middleware",
    "oss/python/deepagents/overview",
    "oss/python/deepagents/subagents",
    "oss/python/deepagents/streaming",
    "oss/python/deepagents/frontend/subagent-streaming",
    "oss/python/deepagents/backends",
    "oss/python/langgraph/overview",
    "oss/python/langgraph/quickstart",
]

# NOTE: this file only defines settings so far. `requests`, `Document`,
# `InMemoryVectorStore`, `OllamaEmbeddings` and the text splitter are imported
# for the next steps (download pages -> split -> embed -> store), which are
# not written yet.
