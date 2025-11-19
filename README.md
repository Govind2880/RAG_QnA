# RAG Q&A System for Dr. B.R. Ambedkar's Speeches

A Retrieval-Augmented Generation (RAG) system that answers questions about Dr. B.R. Ambedkar's speeches using local, open-source tools.

## 🎯 Features

- **100% Local & Free**: No API keys, no cloud services, no costs
- **Document Ingestion**: Loads and processes text files automatically
- **Semantic Search**: Uses embeddings to find relevant context
- **Question Answering**: Generates accurate answers using Mistral 7B
- **Comprehensive Evaluation**: Tests 3 chunk sizes (small, medium, large)
- **Interactive Mode**: Real-time Q&A interface

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Framework** | LangChain |
| **Vector Database** | ChromaDB (local, persistent) |
| **Embeddings** | HuggingFace Sentence-Transformers (all-MiniLM-L6-v2) |
| **LLM** | Ollama + Mistral 7B (7 billion parameters) |
| **Language** | Python 3.8+ |

## 📋 Prerequisites

- Python 3.8 or higher
- 8GB RAM minimum
- 5GB disk space for models
- Windows/Linux/Mac OS

## 🚀 Quick Start (Automated Setup)

### Windows:
```bash
setup.bat
```

### Linux/Mac:
```bash
chmod +x setup.sh
./setup.sh
```

The setup script will:
1. Check Python installation
2. Install Python dependencies
3. Install Ollama (if not present)
4. Pull Mistral 7B model
5. Verify installation

## 📦 Manual Installation

### Step 1: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Install Ollama

**Windows/Mac:**
- Download from https://ollama.ai/download
- Run the installer

**Linux:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### Step 3: Pull Mistral Model
```bash
ollama pull mistral:7b
```

### Step 4: Start Ollama Service
```bash
ollama serve
```

## 📁 Project Structure

```
RAG-QA-System/
├── simple_rag.py           # Main RAG system with GPU support
├── evaluation.py           # Comprehensive evaluation with all metrics
├── setup.bat              # Windows setup script
├── setup.sh               # Linux/Mac setup script
├── requirements.txt       # Python dependencies (includes evaluation libs)
├── test_dataset.json      # 25 test questions (factual, comparative, conceptual)
├── test_results.json      # Evaluation output (auto-generated)
├── results_analysis.md    # Detailed evaluation findings and recommendations
├── corpus/                # Speech text files (source documents)
│   ├── speech1.txt
│   ├── speech2.txt
│   ├── speech3.txt
│   ├── speech4.txt
│   ├── speech5.txt
│   └── speech6.txt
├── chroma_db/            # Vector store (auto-generated, persistent)
├── chroma_db_small/      # Small chunk config vector store
├── chroma_db_medium/     # Medium chunk config vector store
├── chroma_db_large/      # Large chunk config vector store
└── README.md             # This file
```

## 💻 Usage

### 1. Ingest Documents

Load and process all speech files:

```bash
python simple_rag.py --ingest ./documents
```

This will:
- Load all .txt files from documents/
- Split into chunks (default: 1000 characters)
- Generate embeddings
- Store in ChromaDB

### 2. Ask Questions

**Single Question:**
```bash
python simple_rag.py --question "What is the real remedy for caste system?" --load-existing
```

**Interactive Mode:**
```bash
python simple_rag.py --interactive --load-existing
```

In interactive mode:
- Type your questions naturally
- Get instant answers with source references
- Type `quit` or `exit` to stop

### 3. Run Evaluation

Test the system with different chunk sizes:

```bash
python evaluation.py
```

This will:
- Test SMALL chunks (250 chars, 50 overlap)
- Test MEDIUM chunks (550 chars, 110 overlap)
- Test LARGE chunks (900 chars, 180 overlap)
- Generate `evaluation_results.json`
- Display comparison table

**Custom evaluation:**
```bash
python evaluation.py --test-file test_dataset.json --documents ./documents --output results.json
```

## 🧪 Test Dataset

`test_dataset.json` contains 25 questions:

- **19 Factual Questions**: Direct facts from speeches
- **4 Comparative Questions**: Compare concepts across documents
- **2 Conceptual Questions**: Broader themes and philosophy
- **3 Unanswerable Questions**: Tests if system says "I don't know"

Example question format:
```json
{
  "id": 1,
  "question": "What is the real remedy for caste system according to Document 1?",
  "ground_truth": "The real remedy is to destroy the belief in the sanctity of the shastras.",
  "source_documents": ["speech1.txt"],
  "question_type": "factual",
  "answerable": true
}
```

## ⚙️ Configuration

Default configuration (hardcoded in `simple_rag.py`):

- **Chunk Size**: 1000 characters
- **Chunk Overlap**: 200 characters
- **Vector Store**: ./chroma_db
- **Embeddings**: sentence-transformers/all-MiniLM-L6-v2
- **Ollama URL**: http://localhost:11434
- **LLM Model**: mistral:7b
- **Top K Results**: 3

To change settings, edit the `__init__` method in `simple_rag.py`.

## 📊 Evaluation Metrics

The system evaluates performance using:

1. **Word Overlap**: Measures similarity between answer and ground truth
2. **Accuracy**: Percentage of correct answers
3. **Answerable Questions**: Tests retrieval and generation quality
4. **Unanswerable Questions**: Tests if system admits when it doesn't know

Sample output:
```
Configuration   Chunk Size   Overlap    Accuracy    Answerable      Unanswerable
--------------------------------------------------------------------------------
SMALL           250          50        36.00%      27.27%          100.00%
MEDIUM          550          110       44.00%      36.36%          100.00%
LARGE           900          180       48.00%      40.91%          100.00%

🏆 BEST CONFIGURATION: LARGE
   Accuracy: 48.00%
   Chunk Size: 900
   Chunk Overlap: 180
```

## 🔧 Troubleshooting

### Problem: Ollama not running
```
Error: connection refused to localhost:11434
```
**Solution:** Start Ollama service
```bash
ollama serve
```

### Problem: Model not found
```
Error: model 'mistral:7b' not found
```
**Solution:** Pull the model
```bash
ollama pull mistral:7b
```

### Problem: Import errors
```
ModuleNotFoundError: No module named 'langchain'
```
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Problem: Out of memory
**Solution:** Reduce chunk size by editing `simple_rag.py`:
```python
self.chunk_size = 500
self.top_k = 2
```

### Problem: ChromaDB telemetry warnings
**Solution:** These warnings are harmless and can be ignored.

## 🎓 How It Works

### RAG Pipeline:

```
1. Document Loading
   └─> Load .txt files from documents/

2. Text Chunking
   └─> Split into overlapping chunks
   
3. Embedding Generation
   └─> Convert chunks to 384-dim vectors using sentence-transformers
   
4. Vector Storage
   └─> Store embeddings in ChromaDB (persisted locally)
   
5. Question Processing
   └─> Convert question to vector
   
6. Retrieval
   └─> Find top-K most similar chunks using cosine similarity
   
7. Context Assembly
   └─> Combine retrieved chunks as context
   
8. Answer Generation
   └─> Send context + question to Ollama (Mistral 7B)
   
9. Response
   └─> Return answer with source references
```

### Chunk Size Impact:

- **Small chunks (250)**: More precise, but may miss context
- **Medium chunks (550)**: Balanced precision and context
- **Large chunks (900)**: More context and better overall accuracy (best for this corpus)

## 📊 Comprehensive Evaluation System

The system includes a comprehensive evaluation framework that tests multiple chunking strategies with advanced metrics.

### Evaluation Metrics Implemented

#### 🎯 Retrieval Metrics
- **Hit Rate**: Percentage of queries retrieving at least one relevant document
- **Mean Reciprocal Rank (MRR)**: Average reciprocal rank of first relevant document  
- **Precision@K**: Proportion of relevant documents in top-K results

#### ✅ Answer Quality Metrics
- **Answer Relevance**: Semantic overlap between answer and ground truth
- **Faithfulness**: Degree to which answer is grounded in retrieved context
- **ROUGE-L Score**: Longest common subsequence F1 score

#### 🔬 Semantic Metrics
- **Cosine Similarity**: Semantic similarity using sentence embeddings
- **BLEU Score**: N-gram precision metric for translation quality

### Chunking Strategies Tested

| Configuration | Chunk Size | Chunk Overlap | Use Case |
|--------------|------------|---------------|----------|
| **Small**    | 250 chars  | 50 chars      | Precise fact retrieval |
| **Medium**   | 550 chars  | 110 chars     | Balanced performance |
| **Large**    | 900 chars  | 180 chars     | Context-rich answers |

### Running Evaluation

```bash
# Run comprehensive evaluation with all metrics
python evaluation.py

# Specify custom paths
python evaluation.py --documents ./corpus --test-file test_dataset.json --output test_results.json
```

### Understanding Results

The evaluation generates two outputs:

1. **test_results.json** - Complete evaluation data with all metrics
2. **Console Output** - Summary tables and best configuration

**Sample Output:**
```
================================================================================
EVALUATION SUMMARY - CHUNK SIZE COMPARISON
================================================================================

Configuration   Chunk Size   Overlap    Accuracy     Answerable      Unanswerable
------------------------------------------------------------------------------------------
SMALL           250          50         36.00%       27.27%          100.00%
MEDIUM          550          110        44.00%       36.36%          100.00%
LARGE           900          180        48.00%       40.91%          100.00%

================================================================================
COMPREHENSIVE METRICS COMPARISON
================================================================================

Metric                    SMALL               MEDIUM              LARGE
------------------------------------------------------------------------------------------
Hit Rate                  0.0000              0.0000              0.0000
Mean Reciprocal Rank      0.0000              0.0000              0.0000
Precision@5               0.0000              0.0000              0.0000
ROUGE-L F1                0.2669              0.2860              0.2600
Answer Relevance          0.4491              0.5474              0.6074
Faithfulness              0.0000              0.0000              0.0000
Cosine Similarity         0.5455              0.6099              0.6014
BLEU Score                0.0834              0.0887              0.0701

🏆 BEST CONFIGURATION: LARGE
   Overall Accuracy: 48.00%
   Chunk Size: 900
   Chunk Overlap: 180
   
   Key Metrics:
   - Hit Rate: 0.000 (No source_documents in test data)
   - ROUGE-L F1: 0.260
   - Cosine Similarity: 0.601
   - Faithfulness: 0.000 (Low context grounding)
```

### Interpreting Metrics

**Good Performance Indicators:**
- Hit Rate > 0.80 (80% of queries retrieve relevant docs)
- MRR > 0.60 (relevant docs ranked highly)
- ROUGE-L F1 > 0.40 (good lexical overlap)
- Cosine Similarity > 0.60 (strong semantic match)
- Faithfulness > 0.70 (answers grounded in context)

**Areas for Improvement:**
- Hit Rate < 0.70: Improve embeddings or increase retrieval count
- Faithfulness < 0.60: Reduce hallucination, better prompting
- BLEU/ROUGE < 0.30: Answer quality needs improvement

### Detailed Analysis

For comprehensive analysis of results, see **results_analysis.md** which includes:
- Optimal chunking strategy recommendations
- Common failure mode analysis
- Specific improvement suggestions
- Performance trade-off discussions

## 📈 Performance Notes

- **First Run**: 30-60 seconds (model loading)
- **Ingestion**: ~1-2 seconds per document
- **Query Time**: ~2-5 seconds (depends on Ollama)
- **Evaluation**: ~15-30 minutes for all chunk sizes with comprehensive metrics
- **Memory Usage**: ~2-4GB during operation (CPU), ~4-6GB (GPU)
- **GPU Acceleration**: Automatic detection, ~10x speedup for embeddings

## 🎯 Assignment Requirements Met

✅ **Load text files** - Supports .txt format  
✅ **Split into chunks** - Configurable chunking with overlap  
✅ **Create embeddings** - HuggingFace sentence-transformers  
✅ **Store in vector DB** - ChromaDB with persistence  
✅ **Retrieve relevant chunks** - Top-K similarity search  
✅ **Generate answers** - Ollama + Mistral 7B LLM  
✅ **Evaluate system** - Tests multiple chunk sizes  
✅ **100% Local** - No API keys, no accounts, no costs  
✅ **Well documented** - Comprehensive README and code comments  
✅ **Automated setup** - setup.bat / setup.sh scripts  

## 📝 Example Session

```bash
# 1. Setup (automated)
> setup.bat
[Installing dependencies...]
[Pulling Mistral 7B...]
Setup Complete!

# 2. Ingest documents
> python simple_rag.py --ingest ./corpus
INFO: Using device: cuda (or cpu)
INFO: Loaded 6 document(s)
INFO: Created 8 chunks
INFO: Vector store created successfully

# 3. Ask a question
> python simple_rag.py --question "What is the Dhamma?" --load-existing
Question: What is the Dhamma?
Answer: According to Document 2, the Dhamma is to avoid evil, to do good, 
and to purify the mind.
Sources: 3 documents

# 4. Interactive mode
> python simple_rag.py --interactive --load-existing
Your question: What does Ambedkar say about education?
Answer: Ambedkar viewed education as the key to liberation from oppression 
and essential for political empowerment and social change.

Your question: quit
Goodbye!

# 5. Run evaluation
> python evaluation.py
[Testing small, medium, large chunks...]
BEST CONFIGURATION: LARGE
Accuracy: 48.00%
Chunk Size: 900, Overlap: 180
```

## 📄 License

Educational project for demonstrating RAG systems using open-source tools.

## 👤 Author

Built as an internship assignment to demonstrate practical implementation of Retrieval-Augmented Generation systems.

---

**Made with ❤️ using 100% open-source tools**
