# 💰 FinLoRA - Fine-Tuned Financial Q&A Assistant

A powerful financial question-answering system powered by **TinyLlama** with **LoRA fine-tuning**, **FAISS retrieval**, and **Streamlit UI**. Get instant answers to financial questions using a combination of RAG (Retrieval-Augmented Generation) and fine-tuned language models.

## ✨ Features

- 🤖 **TinyLlama-1.1B** - Lightweight yet powerful language model
- 🎯 **LoRA Fine-Tuning** - Efficient parameter-efficient fine-tuning for financial domain
- 🔍 **FAISS Vector Search** - Fast semantic similarity search for document retrieval
- 💬 **Streamlit Web UI** - Clean, user-friendly interface
- 📚 **RAG Pipeline** - Retrieval-Augmented Generation for accurate financial answers
- ⚡ **Pre-trained Models** - Ready-to-use models (no training required)
- 🚀 **Optimized for Speed** - Runs efficiently on CPU and GPU

## 📋 System Requirements

### Minimum Requirements

- **Python**: 3.8 or higher
- **RAM**: 4GB (8GB recommended for smooth performance)
- **Storage**: 3GB for models (auto-downloaded on first run)
- **OS**: Windows, macOS, or Linux

### Recommended

- **GPU**: NVIDIA GPU with CUDA support (for faster inference)
- **RAM**: 8GB or more
- **Storage**: SSD with 5GB free space

## 🚀 Quick Start (2 minutes)

### 1. Clone or Navigate to Project

```bash
cd finance-llm
```

### 2. Create Virtual Environment (Optional but Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
# Using Streamlit (Recommended)
streamlit run src/serve_streamlit.py

# Or using batch file (Windows)
RUN_APP.bat

# Or using shell script (macOS/Linux)
./run_app.sh

# Or using PowerShell (Windows)
.\start_app.ps1
```

### 5. Open in Browser

The app automatically opens at: **http://localhost:8501**

## 📦 Project Structure

```
finance-llm/
├── README.md                          # This file
├── QUICK_START.md                     # Quick reference guide
├── requirements.txt                   # Python dependencies
├── test_accuracy_improvements.py      # Accuracy testing script
│
├── RUN_APP.bat                        # Windows batch runner
├── run_app.sh                         # Unix/Linux shell runner
├── start_app.ps1                      # PowerShell runner
├── start_app.sh                       # Unix/Linux starter
├── stop_app.ps1                       # PowerShell stopper
│
├── src/                               # Source code
│   ├── config.py                      # Configuration and constants
│   ├── retriever.py                   # FAISS retriever for document search
│   ├── your_model_wrapper.py          # TinyLlama + LoRA model wrapper
│   └── serve_streamlit.py             # Streamlit web interface
│
├── data/                              # Data directory
│   └── retrieval_docs/
│       └── docs.json                  # Financial documents for RAG
│
└── models/                            # Pre-trained models (auto-downloaded)
    ├── faiss.index                    # FAISS vector index
    ├── faiss_meta.json                # FAISS metadata
    ├── lora/
    │   └── checkpoint-500/            # LoRA adapter weights
    │       ├── adapter_config.json
    │       ├── adapter_model.safetensors
    │       ├── tokenizer.model
    │       └── ...
    └── offload/                       # Model offloading config
```

## 🔧 Configuration

Edit `src/config.py` to customize:

```python
# Model configuration
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
RETRIEVER_MODEL = "sentence-transformers/all-mpnet-base-v2"

# Generation parameters
MAX_NEW_TOKENS = 128        # Adjust for longer/shorter responses
TEMPERATURE = 0.7           # 0.0 = deterministic, 1.0 = random
TOP_P = 0.9                 # Nucleus sampling parameter
TOP_K = 40                  # Top-K sampling

# Retrieval settings
TOP_K_DOCUMENTS = 3         # Number of documents to retrieve
MIN_RELEVANCE_SCORE = 0.25  # Minimum similarity threshold
```

## 🎯 How It Works

### Architecture

1. **User Query** → Streamlit UI
2. **Retrieval** → FAISS searches for relevant financial documents
3. **Context Building** → Top-K documents are selected
4. **Generation** → TinyLlama with LoRA generates answer using context
5. **Response** → Formatted answer displayed in UI

### Key Components

#### 1. **Retriever** (`retriever.py`)

- Uses Sentence Transformers for embedding
- FAISS index for fast similarity search
- Returns top-K most relevant documents

#### 2. **Model** (`your_model_wrapper.py`)

- TinyLlama-1.1B base model
- LoRA adapter (fine-tuned on financial Q&A)
- Optimized for financial domain knowledge

#### 3. **Web Interface** (`serve_streamlit.py`)

- Clean, intuitive UI
- Real-time processing
- Display source documents
- Response time metrics

## 💡 Usage Examples

### Example 1: Basic Question

**Question:** "What is compound interest?"
**Response:** The system retrieves financial documents about compound interest and generates a comprehensive explanation.

### Example 2: Investment Query

**Question:** "How should I diversify my investment portfolio?"
**Response:** Based on financial best practices in the knowledge base.

### Example 3: Technical Finance

**Question:** "Explain market capitalization and how it's calculated."
**Response:** Detailed explanation with context from financial documents.

## 📊 Performance

- **Model Size**: 1.1B parameters (TinyLlama)
- **Response Time**: 1-5 seconds (depending on system)
- **Memory Usage**: ~2-4GB RAM
- **Accuracy**: Fine-tuned on financial domain dataset

## 🐛 Troubleshooting

### Issue: "Module not found" Error

**Solution:**

```bash
pip install -r requirements.txt
# Make sure you're in the correct directory
```

### Issue: Out of Memory Error

**Solution:**

- Reduce `MAX_NEW_TOKENS` in `config.py`
- Close other applications
- Consider using GPU (CUDA)

### Issue: Models Not Downloading

**Solution:**

```bash
# Models auto-download on first run (~2.5GB)
# Requires stable internet connection
# Manually set HF_HOME environment variable if needed
set HF_HOME=path\to\models  # Windows
export HF_HOME=/path/to/models  # Linux/macOS
```

### Issue: Port 8501 Already in Use

**Solution:**

```bash
# Use a different port
streamlit run src/serve_streamlit.py --server.port 8502
```

### Issue: Slow Response Time

**Solution:**

- Use GPU instead of CPU (if available)
- Reduce `MAX_NEW_TOKENS`
- Reduce `TOP_K_DOCUMENTS`
- Close other applications using RAM

## 🔄 Model Details

### Base Model

- **TinyLlama-1.1B-Chat-v1.0**
- Lightweight LLM optimized for chat
- 1.1 billion parameters

### Fine-tuning

- **Method**: LoRA (Low-Rank Adaptation)
- **Adapter**: checkpoint-500
- **Domain**: Financial Q&A
- **Parameters**: Efficient, only adapter weights added

### Embeddings

- **Model**: sentence-transformers/all-mpnet-base-v2
- **Purpose**: Convert text to vectors for FAISS retrieval
- **Dimension**: 768-dimensional embeddings

## 🧪 Testing & Accuracy

Run the accuracy testing script:

```bash
python test_accuracy_improvements.py
```

This script evaluates:

- Answer relevance
- Factual accuracy
- Response quality
- Generation time

## 📝 API Usage (Python)

```python
from src.retriever import get_retriever
from src.your_model_wrapper import get_model

# Get components
retriever = get_retriever()
model = get_model()

# Get relevant documents
query = "What is a stock?"
docs = retriever.retrieve(query, top_k=3)

# Generate answer
response = model.generate(query, docs)
print(response)
```

## 🔐 Dependencies

| Package               | Version | Purpose                 |
| --------------------- | ------- | ----------------------- |
| torch                 | Latest  | Deep learning framework |
| transformers          | Latest  | Hugging Face models     |
| peft                  | Latest  | LoRA implementation     |
| sentence-transformers | Latest  | Embeddings              |
| faiss-cpu             | Latest  | Vector search           |
| streamlit             | Latest  | Web UI                  |
| accelerate            | Latest  | Model acceleration      |
| optimum               | Latest  | Optimization            |

## 📥 Installation Details

### What Gets Downloaded (First Run)

1. **TinyLlama-1.1B** (~1.1GB)
2. **Sentence Transformers** (~400MB)
3. **LoRA Adapter** (~100MB)
4. **FAISS Index** (~1GB)
5. **Other Dependencies** (~100MB)

**Total**: ~2.7GB of models

## 🚀 Performance Optimization

### For CPU Users

```python
# In config.py
MAX_NEW_TOKENS = 64  # Reduce for speed
TEMPERATURE = 0.5    # Lower temperature for faster generation
```

### For GPU Users

```bash
# Ensure CUDA is installed
python -c "import torch; print(torch.cuda.is_available())"
```

## 📚 Learning Resources

- [TinyLlama Documentation](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
- [PEFT (LoRA) Documentation](https://huggingface.co/docs/peft)
- [FAISS Documentation](https://faiss.ai/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## 🤝 Contributing

To improve this project:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 📧 Support

For issues, questions, or suggestions:

- Open an issue on GitHub
- Check the QUICK_START.md file
- Review configuration settings in `src/config.py`

## 🎓 Project Credits

Built with:

- **TinyLlama** by Zhang et al.
- **PEFT** by Hugging Face
- **FAISS** by Facebook AI
- **Streamlit** for the web interface

## 🔍 Project Summary

**FinLoRA** is a production-ready financial Q&A system that combines:

- ✅ Lightweight model (1.1B parameters)
- ✅ Efficient fine-tuning (LoRA)
- ✅ Fast retrieval (FAISS)
- ✅ User-friendly interface (Streamlit)

Perfect for financial professionals, students, and anyone needing quick, accurate financial information.

---

**Last Updated**: December 2024
**Version**: 1.0
**Status**: Ready for Production
