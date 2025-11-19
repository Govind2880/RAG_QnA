"""
Simple RAG Q&A System for Dr. B.R. Ambedkar's Speeches
Uses: LangChain + Ollama (Mistral 7B) + ChromaDB + HuggingFace Embeddings
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Any
import logging
import torch

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


class SimpleRAG:
    """Simple RAG system for Q&A on Ambedkar's speeches."""
    
    def __init__(self):
        """Initialize the RAG system with default configuration."""
        # Configuration (hardcoded, no .env needed)
        self.chunk_size = 1000
        self.chunk_overlap = 200
        self.persist_directory = "./chroma_db"
        self.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        self.ollama_model = "mistral:7b"
        self.ollama_base_url = "http://localhost:11434"
        self.top_k = 3
        
        # Detect and configure GPU
        self.device = self._detect_device()
        
        # Components
        self.embeddings = None
        self.vectorstore = None
        self.qa_chain = None
        
        logger.info("SimpleRAG initialized")
    
    def _detect_device(self) -> str:
        """Detect if GPU is available and return device."""
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            logger.info(f"✓ GPU detected: {gpu_name} ({gpu_memory:.2f} GB)")
            return 'cuda'
        else:
            logger.info("✗ No GPU detected, using CPU")
            return 'cpu'
    
    def load_documents(self, documents_path: str) -> List:
        """
        Load text documents from a file or directory.
        
        Args:
            documents_path: Path to .txt file or directory containing .txt files
            
        Returns:
            List of loaded documents
        """
        path = Path(documents_path)
        
        if path.is_file():
            # Load single file
            logger.info(f"Loading single file: {documents_path}")
            loader = TextLoader(documents_path)
            documents = loader.load()
        else:
            # Load all .txt files from directory
            logger.info(f"Loading all .txt files from: {documents_path}")
            loader = DirectoryLoader(
                documents_path,
                glob="**/*.txt",
                loader_cls=TextLoader
            )
            documents = loader.load()
        
        logger.info(f"Loaded {len(documents)} document(s)")
        return documents
    
    def chunk_documents(self, documents: List) -> List:
        """
        Split documents into smaller chunks.
        
        Args:
            documents: List of documents to chunk
            
        Returns:
            List of document chunks
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks from {len(documents)} documents")
        return chunks
    
    def create_embeddings(self):
        """Initialize the HuggingFace embeddings model with GPU support."""
        logger.info(f"Loading embeddings model: {self.embedding_model}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model,
            model_kwargs={'device': self.device},
            encode_kwargs={
                'normalize_embeddings': True,
                'batch_size': 32 if self.device == 'cuda' else 8
            }
        )
        logger.info(f"Embeddings model loaded on {self.device.upper()}")
    
    def create_vectorstore(self, chunks: List):
        """
        Create ChromaDB vector store from document chunks.
        
        Args:
            chunks: List of document chunks
        """
        if not self.embeddings:
            self.create_embeddings()
        
        logger.info(f"Creating ChromaDB vector store at: {self.persist_directory}")
        logger.info(f"Processing {len(chunks)} chunks on {self.device.upper()}...")
        
        self.vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        logger.info("Vector store created and persisted successfully")
        
        # Show GPU memory usage if available
        if self.device == 'cuda':
            allocated = torch.cuda.memory_allocated(0) / 1024**2
            cached = torch.cuda.memory_reserved(0) / 1024**2
            logger.info(f"GPU Memory: {allocated:.2f} MB allocated, {cached:.2f} MB cached")
    
    def load_vectorstore(self):
        """Load existing ChromaDB vector store."""
        if not self.embeddings:
            self.create_embeddings()
        
        logger.info(f"Loading existing vector store from: {self.persist_directory}")
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        logger.info("Vector store loaded successfully")
    
    def setup_qa_chain(self):
        """Setup the Question-Answering chain with Ollama."""
        if not self.vectorstore:
            raise ValueError("Vector store not initialized. Run ingest_documents() first.")
        
        # Initialize Ollama LLM
        logger.info(f"Initializing Ollama with model: {self.ollama_model}")
        llm = Ollama(
            model=self.ollama_model,
            base_url=self.ollama_base_url,
            temperature=0.7
        )
        
        # Create retriever
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.top_k}
        )
        
        # Define prompt template
        prompt_template = """Use the following pieces of context from Dr. B.R. Ambedkar's speeches to answer the question at the end. 
If you don't know the answer based on the context, just say "I don't have enough information in the provided documents to answer this question."

Context:
{context}

Question: {question}

Answer: """
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create QA chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        logger.info("QA chain setup complete")
    
    def ingest_documents(self, documents_path: str):
        """
        Complete ingestion pipeline: load, chunk, embed, and store documents.
        
        Args:
            documents_path: Path to document(s)
        """
        logger.info("=== Starting Document Ingestion ===")
        
        # Load documents
        documents = self.load_documents(documents_path)
        
        # Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Create vector store
        self.create_vectorstore(chunks)
        
        logger.info("=== Document Ingestion Complete ===")
    
    def ask(self, question: str) -> Dict[str, Any]:
        """
        Ask a question and get an answer based on the documents.
        
        Args:
            question: User's question
            
        Returns:
            Dictionary with question, answer, and source documents
        """
        if not self.qa_chain:
            self.setup_qa_chain()
        
        logger.info(f"Processing question: {question}")
        
        # Track GPU memory usage during query
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        
        # Get response
        response = self.qa_chain.invoke({"query": question})
        
        if self.device == 'cuda':
            peak_memory = torch.cuda.max_memory_allocated(0) / 1024**2
            logger.info(f"Peak GPU memory during query: {peak_memory:.2f} MB")
        
        result = {
            "question": question,
            "answer": response["result"],
            "source_documents": [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata
                }
                for doc in response.get("source_documents", [])
            ]
        }
        
        return result
    
    def evaluate(self, test_file: str) -> Dict[str, Any]:
        """
        Evaluate the RAG system on a test dataset.
        
        Args:
            test_file: Path to JSON file with test questions
            
        Returns:
            Evaluation results
        """
        logger.info(f"=== Starting Evaluation on {test_file} ===")
        
        # Load test data
        with open(test_file, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        
        questions = test_data.get("test_questions", [])
        logger.info(f"Loaded {len(questions)} test questions")
        
        results = []
        correct_answerable = 0
        total_answerable = 0
        
        for item in questions:
            question_id = item["id"]
            question = item["question"]
            ground_truth = item["ground_truth"]
            is_answerable = item.get("answerable", True)
            
            # Get system answer
            try:
                result = self.ask(question)
                system_answer = result["answer"]
            except Exception as e:
                logger.error(f"Error processing question {question_id}: {e}")
                system_answer = "Error generating answer"
            
            # Simple evaluation: check if answer is similar to ground truth
            # For unanswerable questions, check if system says it doesn't know
            if is_answerable:
                total_answerable += 1
                # Basic similarity check (can be improved with better metrics)
                ground_lower = ground_truth.lower()
                answer_lower = system_answer.lower()
                
                # Check if key concepts from ground truth appear in answer
                key_words = set(ground_lower.split())
                answer_words = set(answer_lower.split())
                overlap = len(key_words.intersection(answer_words))
                similarity = overlap / len(key_words) if key_words else 0
                
                if similarity > 0.3:  # At least 30% word overlap
                    correct_answerable += 1
                    is_correct = True
                else:
                    is_correct = False
            else:
                # Unanswerable question - check if system admits not knowing
                dont_know_phrases = [
                    "don't know",
                    "don't have",
                    "not available",
                    "cannot answer",
                    "no information"
                ]
                is_correct = any(phrase in system_answer.lower() for phrase in dont_know_phrases)
            
            results.append({
                "id": question_id,
                "question": question,
                "ground_truth": ground_truth,
                "system_answer": system_answer,
                "is_answerable": is_answerable,
                "is_correct": is_correct
            })
            
            logger.info(f"Question {question_id}: {'✓' if is_correct else '✗'}")
        
        # Calculate metrics
        accuracy = (correct_answerable / total_answerable * 100) if total_answerable > 0 else 0
        
        summary = {
            "total_questions": len(questions),
            "answerable_questions": total_answerable,
            "correct_answers": correct_answerable,
            "accuracy": accuracy,
            "results": results
        }
        
        logger.info(f"=== Evaluation Complete ===")
        logger.info(f"Accuracy: {accuracy:.2f}% ({correct_answerable}/{total_answerable})")
        
        return summary


def main():
    """Main function to run the RAG system."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Simple RAG Q&A System for Ambedkar's Speeches"
    )
    parser.add_argument(
        '--ingest',
        type=str,
        help='Path to document(s) to ingest (file or directory)'
    )
    parser.add_argument(
        '--question',
        type=str,
        help='Ask a single question'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Start interactive Q&A session'
    )
    parser.add_argument(
        '--evaluate',
        type=str,
        help='Path to test JSON file for evaluation'
    )
    parser.add_argument(
        '--load-existing',
        action='store_true',
        help='Load existing vector store instead of creating new one'
    )
    
    args = parser.parse_args()
    
    # Initialize RAG system
    rag = SimpleRAG()
    
    try:
        # Ingest documents
        if args.ingest:
            rag.ingest_documents(args.ingest)
        elif args.load_existing:
            rag.load_vectorstore()
            rag.setup_qa_chain()
        
        # Ask single question
        if args.question:
            if not rag.qa_chain:
                rag.load_vectorstore()
                rag.setup_qa_chain()
            
            result = rag.ask(args.question)
            print(f"\nQuestion: {result['question']}")
            print(f"\nAnswer: {result['answer']}")
            print(f"\nSources: {len(result['source_documents'])} documents")
        
        # Interactive mode
        elif args.interactive:
            if not rag.qa_chain:
                rag.load_vectorstore()
                rag.setup_qa_chain()
            
            print("\n=== Interactive Q&A Mode ===")
            print(f"Device: {rag.device.upper()}")
            print("Type 'quit' or 'exit' to stop\n")
            
            while True:
                question = input("Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', '']:
                    print("Goodbye!")
                    break
                
                result = rag.ask(question)
                print(f"\nAnswer: {result['answer']}\n")
        
        # Evaluate
        elif args.evaluate:
            if not rag.qa_chain:
                rag.load_vectorstore()
                rag.setup_qa_chain()
            
            results = rag.evaluate(args.evaluate)
            
            # Save results
            output_file = "evaluation_results.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"\n=== Evaluation Summary ===")
            print(f"Total Questions: {results['total_questions']}")
            print(f"Answerable Questions: {results['answerable_questions']}")
            print(f"Correct Answers: {results['correct_answers']}")
            print(f"Accuracy: {results['accuracy']:.2f}%")
            print(f"\nDetailed results saved to: {output_file}")
        
        else:
            parser.print_help()
    
    except Exception as e:
        logger.error(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
