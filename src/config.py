import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Workspace Root
BASE_DIR = Path(__file__).resolve().parent.parent

# Configuration parameters specified in TRD
DOCS_DIR = os.getenv("DOCS_DIR", str(BASE_DIR / "data" / "docs"))
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", str(BASE_DIR / "chroma_db"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")

# API Keys helper
def get_api_keys():
    load_dotenv(BASE_DIR / ".env", override=True)
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip()
    return openai_key, gemini_key

def get_llm(model_name: str = None, temperature: float = 0.0):
    """
    Instantiates and returns the configured LangChain chat model.
    Supports OpenAI (ChatOpenAI) and Google Gemini (ChatGoogleGenerativeAI).
    """
    load_dotenv(BASE_DIR / ".env", override=True)
    target_model = model_name or os.getenv("MODEL_NAME", "gpt-4o-mini")
    openai_key, gemini_key = get_api_keys()

    # Check for Gemini preference or fallback
    if "gemini" in target_model.lower() or (gemini_key and not openai_key):
        if not gemini_key:
            raise ValueError("GEMINI_API_KEY is empty. Please set a valid Gemini API key in your .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI
        gemini_model = target_model if "gemini" in target_model.lower() else "gemini-3.6-flash"
        return ChatGoogleGenerativeAI(
            model=gemini_model,
            temperature=temperature,
            google_api_key=gemini_key
        )

    # Default to OpenAI if key is present or specified
    if openai_key:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=target_model,
            temperature=temperature,
            api_key=openai_key
        )

    # If GEMINI_API_KEY is available as backup
    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=temperature,
            google_api_key=gemini_key
        )

    raise ValueError(
        "No valid API key found. Please set OPENAI_API_KEY or GEMINI_API_KEY in your .env file."
    )

def get_embeddings():
    """
    Instantiates and returns the configured LangChain Embeddings model.
    Uses OpenAIEmbeddings if OPENAI_API_KEY is available, or HuggingFaceEmbeddings as a local fallback.
    """
    openai_key, _ = get_api_keys()
    if openai_key:
        try:
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=openai_key
            )
        except Exception as e:
            print(f"[Warning] Failed to initialize OpenAIEmbeddings: {e}. Falling back to HuggingFaceEmbeddings.")

    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
