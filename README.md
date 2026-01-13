# 🏦 Corporate Credit Rating Multi-Agent System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Multi--Agent-green)](https://github.com/langchain-ai/langgraph)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Graduation Project**: An advanced Multi-Agent System that combines Machine Learning ensemble models with LLM reasoning to automate corporate credit rating prediction (AAA to CCC/D scale) with full explainability through SHAP analysis.

## 🎯 Overview

This system simulates a professional credit rating agency workflow by orchestrating multiple specialized ML agents:
- **4 Specialist Agents**: Liquidity, Profitability, Cashflow, and Activity analyzers
- **Ensemble Models**: Meta-Learner (LightGBM) + Stacking (LGBM/RF/CatBoost) for robust predictions
- **Explainable AI**: SHAP waterfall charts showing how each financial metric influences the rating
- **RAG Pipeline**: Retrieval-Augmented Generation using FAISS for methodology documents (S&P, Moody's guidelines)
- **Investment Advisory**: Automated buy/sell recommendations based on credit analysis and market data

### Key Features
✅ **Interpretable Predictions**: SHAP explanations for every rating decision  
✅ **Multi-Source Intelligence**: Combines quantitative ML models with qualitative RAG context  
✅ **Real-time Visualization**: Interactive Plotly charts (SHAP waterfall, radar, probability distributions)  
✅ **Conversational Interface**: Chainlit chat UI with streaming responses  
✅ **Shadow Mode Detection**: Binary PD model flags high-risk cases despite investment-grade ratings  
✅ **PDF Report Generation**: Professional credit rating reports with charts

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Chainlit UI                       │
└───────────────────┬─────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────┐
│              LangGraph Orchestrator                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐          │
│  │Quant Node│→ │LLM Node  │→ │Report    │          │
│  │          │  │          │  │Generation│          │
│  └──────────┘  └──────────┘  └──────────┘          │
└───────────────────┬─────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────┐
│          Specialist Agents (ML Models)              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │Liquidity │ │Profit-   │ │Cashflow  │ │Activity│ │
│  │Agent     │ │ability   │ │Agent     │ │Agent   │ │
│  └──────────┘ └──────────┘ └──────────┘ └────────┘ │
└───────────────────┬─────────────────────────────────┘
                    │
┌───────────────────▼─────────────────────────────────┐
│         Meta-Learner + Stacking Ensemble            │
│         ↓                                           │
│    Credit Rating (AAA-CCC/D) + PD                   │
└─────────────────────────────────────────────────────┘
```

## 📋 Prerequisites

- Python 3.10+
- OpenAI API key (for LLM reasoning) or Gemini API key
- 8GB+ RAM (for ML models and FAISS indexes)
- [Optional] CUDA GPU for faster inference

## 🚀 Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/credit-rating-agent.git
cd credit-rating-agent
```

### 2. Create virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API keys
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=your_openai_key_here
# Or use Gemini:
# GOOGLE_API_KEY=your_gemini_key_here
```

## 🎮 Usage

### Start the Chat Interface
```bash
chainlit run chainlit_app.py -w
```

The `-w` flag enables auto-reload during development.

### Example Queries
```
🔹 "Predict the credit rating for Apple Inc. (AAPL)"
🔹 "Should I invest in this company?"
🔹 "Explain why the rating is BBB"
🔹 "What are the key risk factors?"
🔹 "Compare with industry benchmarks"
```

### API Usage (Python)
```python
from agents.graph_agent import create_credit_rating_graph, run_credit_assessment

# Initialize graph
graph = create_credit_rating_graph()

# Run assessment
result = run_credit_assessment(
    graph=graph,
    company_name="Example Corp",
    features={
        "Current Ratio": 1.5,
        "Debt/Equity Ratio": 0.8,
        "ROE - Return On Equity": 0.15,
        # ... 17 financial ratios total
    }
)

print(result["final_report"])
```

## 📊 Project Structure

```
.
├── agents/                      # Agent implementations
│   ├── graph_agent.py          # LangGraph orchestration
│   ├── Cores.py                # ML ensemble orchestrator
│   ├── specialist.py           # Individual ML agents
│   ├── investment_advisor.py   # Investment recommendations
│   ├── rag_utils.py            # RAG pipeline (FAISS)
│   └── visualization_agent.py  # Plotly chart generation
├── utils/                       # Utility modules
│   ├── yfinance_client.py      # Market data fetching
│   ├── pdf_generator.py        # Report generation
│   └── smart_retriever.py      # Intelligent RAG retrieval
├── Model/                       # Trained ML models
│   ├── mas_agent_L.pkl         # Liquidity specialist
│   ├── mas_agent_P.pkl         # Profitability specialist
│   ├── mas_agent_CF.pkl        # Cashflow specialist
│   ├── mas_agent_C.pkl         # Activity specialist
│   ├── mas_agent_CRA_LGBM.pkl  # Meta-learner
│   └── model_stacking_*.pkl    # Stacking ensemble
├── data/                        # RAG knowledge base
│   ├── PDF/methodology/        # Rating methodology docs
│   └── pdf_index/              # FAISS vector stores
├── chainlit_app.py             # Main entry point
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🧪 Model Performance

| Model Component | Accuracy | Cohen's Kappa |
|----------------|----------|---------------|
| Liquidity Agent | 85.3% | 0.821 |
| Profitability Agent | 87.1% | 0.845 |
| Meta-Learner (LGBM) | 91.2% | 0.889 |
| **Stacking Ensemble** | **93.4%** | **0.916** |

*Evaluated on held-out test set of 500 companies*

## 🛠️ Technologies

- **Orchestration**: LangGraph, LangChain
- **ML Models**: LightGBM, CatBoost, Random Forest, Scikit-learn
- **Explainability**: SHAP (SHapley Additive exPlanations)
- **Vector Store**: FAISS (Facebook AI Similarity Search)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2)
- **LLMs**: OpenAI GPT-4 / Google Gemini
- **Visualization**: Plotly, Matplotlib
- **UI**: Chainlit
- **Data Processing**: Pandas, NumPy

## 📚 References

- S&P Global Ratings Methodology
- Moody's Rating Symbols and Definitions
- Lundberg & Lee (2017): "A Unified Approach to Interpreting Model Predictions" (SHAP paper)

## 📄 License

MIT License - See [LICENSE](LICENSE) file for details

## 👤 Author

**[Your Name]**  
Graduation Project - [University Name]  
📧 Email: your.email@example.com  
🔗 LinkedIn: [Your LinkedIn]

## 🙏 Acknowledgments

- Thesis Advisor: [Advisor Name]
- Dataset: Compustat Financial Database
- Inspiration: S&P, Moody's, and Fitch rating methodologies
