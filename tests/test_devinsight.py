import os
import sys
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.vectorstore import ingest_documents, get_retriever
from src.tools import internal_rag_tool, python_executor_tool, web_search_tool, get_all_tools

class TestDevInsight(unittest.TestCase):

    def test_01_config_defaults(self):
        """Test configuration defaults."""
        self.assertEqual(config.CHUNK_SIZE, 500)
        self.assertEqual(config.CHUNK_OVERLAP, 50)
        self.assertTrue(isinstance(config.DOCS_DIR, str))
        self.assertTrue(isinstance(config.CHROMA_DB_DIR, str))

    def test_02_vectorstore_ingestion(self):
        """Test loading and ingesting sample documents."""
        sample_doc_path = Path(config.DOCS_DIR) / "sample_tech_doc.txt"
        self.assertTrue(sample_doc_path.exists(), f"Sample doc missing at {sample_doc_path}")

        vectorstore = ingest_documents(config.DOCS_DIR, config.CHROMA_DB_DIR)
        self.assertIsNotNone(vectorstore)

        retriever = get_retriever(config.CHROMA_DB_DIR, search_k=2)
        self.assertIsNotNone(retriever)

        # Test retriever invocation
        docs = retriever.invoke("Chunk Size")
        self.assertGreater(len(docs), 0, "Retriever failed to return documents for query 'Chunk Size'")

    def test_03_tools_initialization(self):
        """Test tool definitions and list function."""
        tools = get_all_tools()
        self.assertEqual(len(tools), 3)

        tool_names = [t.name for t in tools]
        self.assertIn("internal_rag_tool", tool_names)
        self.assertIn("python_executor_tool", tool_names)
        self.assertIn("web_search_tool", tool_names)

    def test_04_python_executor_tool(self):
        """Test executing valid Python code via python_executor_tool."""
        result = python_executor_tool.invoke({"code": "print(2 + 2)"})
        self.assertIn("4", result)

    def test_05_internal_rag_tool(self):
        """Test invoking internal RAG tool."""
        result = internal_rag_tool.invoke({"query": "DevInsight Technical Architecture"})
        self.assertIsNotNone(result)
        self.assertNotIn("Error", result)

if __name__ == "__main__":
    unittest.main()
