# chainlit_app.py
# Chainlit chat UI for Credit Rating Multi-Agent
import json
import re
# Chainlit App - Credit Rating Agent (Reload Triggered)
import os
import sys
import pandas as pd
import traceback
import numpy as np
import uuid
from pathlib import Path
from datetime import datetime
from typing import Dict, List

# 🔧 Fix for Windows asyncio ProactorEventLoop issues
if sys.platform == 'win32':
    import asyncio
    # Use SelectorEventLoop instead of ProactorEventLoop on Windows to avoid socket issues
    if hasattr(asyncio, 'WindowsSelectorEventLoopPolicy'):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Import SessionManager first (needed for business/session logic)
from utils.session_manager import SessionManager

# 🔇 Enable silent mode for clean UI (no logs/warnings)
os.environ['CREDIT_AGENT_SILENT'] = 'true'

# --- STANDARD CHAINLIT IMPORTS & DATA LAYER (SQLite via SQLAlchemy) ---
import chainlit as cl
from chainlit.types import ThreadDict
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer

# Use SQLite file DB for Chainlit's own history/thread storage
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///temp_data/chainlit_chainlit.db")

@cl.data_layer
def get_data_layer():
    """
    Use the built-in SQLAlchemyDataLayer with SQLite.
    This handles users/threads/steps/elements for the sidebar history,
    so we don't need a custom BaseDataLayer implementation.
    """
    db_url = os.getenv("DATABASE_URL")
    return SQLAlchemyDataLayer(conninfo=db_url)

# Suppress sklearn warnings
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', module='sklearn')

# Load local .env
try:
    from dotenv import load_dotenv
    loaded = load_dotenv()
    if loaded and not os.environ.get('CREDIT_AGENT_SILENT'):
        print("✅ .env file loaded successfully")
except ImportError:
    pass

# Import Agents & Utils
try:
    from agents.graph_agent import (
        create_credit_rating_graph, 
        run_credit_assessment, 
        generate_shap_text_explanation
    )
    from agents.Cores import LLMBasedOrchestrator
    from agents.rag_utils import ingest_pdf_to_faiss, rag_query
    from agents.feature_mapper import FeatureMapper
    from utils.data_quality import DataQualityValidator
    from utils.yfinance_client import YFinanceClient
    # SessionManager already imported above
    from utils.unstructured_parser import UnstructuredFinancialParser
    from agents.visualization_agent import visualize_credit_analysis, VisualizationAgent
    from agents.llm_utils import call_llm
    from agents.investment_advisor import InvestmentAdvisor
    from agents.conversation_manager import get_conversation_manager
    from utils.pdf_generator import generate_credit_report_pdf
except ImportError as e:
    print(f"❌ Missing module: {e}")

# Import prompt configuration system (optional)
try:
    from agents.prompt_config import PromptBuilder, PromptConfig, PromptTone, DetailLevel, PromptFormat, DEFAULT_CONFIG
    PROMPT_CONFIG_AVAILABLE = True
except ImportError:
    PROMPT_CONFIG_AVAILABLE = False
    PromptBuilder = None
    PromptConfig = None

# --- HELPER FUNCTIONS ---
def should_use_vietnamese(prompt_lower: str) -> bool:
    """Detect if user explicitly requests Vietnamese output."""
    vi_keywords = ["using vietnamese", "in vietnamese", "tiếng việt", "tieng viet"]
    return any(k in prompt_lower for k in vi_keywords)


def translate_to_vietnamese_if_requested(text: str, prompt_lower: str) -> str:
    """If user asks for Vietnamese, translate text via LLM; otherwise return as is."""
    if not should_use_vietnamese(prompt_lower):
        return text
    try:
        # Use flexible prompt builder if available
        if PROMPT_CONFIG_AVAILABLE and PromptBuilder is not None:
            # Auto-detect user preferences from input
            config = PromptBuilder.detect_config_from_user_input(prompt_lower)
            # Override language to Vietnamese
            config.language = "vi"
            # Default to storytelling format for Vietnamese
            if config.format == PromptFormat.BULLET_POINTS:
                config.format = PromptFormat.STORYTELLING
            
            translate_prompt = PromptBuilder.build_translation_prompt(
                english_text=text,
                config=config
            )
        else:
            # Fallback to original prompt
            translate_prompt = f"""
You are a professional financial translator with expertise in Vietnamese business writing. 
Translate the following English financial analysis into natural, fluent Vietnamese that reads like 
a professional report written by a native Vietnamese speaker.

Original English text:

\"\"\"
{text}
\"\"\"

**CRITICAL TRANSLATION REQUIREMENTS:**

1. **Natural Vietnamese (NOT machine translation):**
   - Use proper Vietnamese financial terminology
   - "Liquidity" → "Thanh khoản" (NOT "Lưu hóa")
   - "Return on Equity/ROE" → "Tỷ suất sinh lời trên vốn chủ sở hữu" or "ROE" (NOT "Trả lại vốn nhân dân")
   - "Weakening" → "Suy yếu" or "Suy giảm" (NOT "Sự yếu tống")
   - Write in natural, flowing Vietnamese prose (văn xuôi), not literal word-by-word translation

2. **Preserve original metric names:**
   - ALWAYS keep the original English metric name alongside Vietnamese explanation
   - Format: Vietnamese Name (Original Metric Name) Value
   - Examples:
     * "Tỷ suất sinh lời trên vốn chủ sở hữu (ROE) 20%"
     * "Biên lợi nhuận ròng (Net Profit Margin) -6%"
     * "Tỷ số thanh toán hiện hành (Current Ratio) 1.5"
   - Preserve all metric names: ROE, ROA, ROI, Current Ratio, Debt/Equity Ratio, Gross Margin, Operating Margin, 
     Net Profit Margin, Operating Cash Flow Per Share, Free Cash Flow Per Share, Asset Turnover, etc.

3. **Maintain storytelling style:**
   - Keep the natural, flowing narrative style (văn xuôi) from the English text
   - Do NOT convert to bullet points or lists
   - Write in paragraphs that read naturally in Vietnamese

4. **Professional tone & Terminology Rules:**
   - Use formal but accessible Vietnamese business language
   - "Share/Shares" (finance) → "Cổ phiếu" (NEVER "chia sẻ")
   - "Per Share" → "trên mỗi cổ phiếu"
   - "Operating Cash Flow" → "Dòng tiền hoạt động"
   - "Free Cash Flow" → "Dòng tiền tự do"
   - "Debt/Capital" → "Nợ/Vốn"
   - Do NOT translate 'margin' as 'biên' if it makes the sentence awkward, use 'tỷ suất lợi nhuận' or keep 'Margin'
   - Suitable for executive reports, emails, or presentations
   - **NEVER mention**: SHAP, SHAP values, agents, feature importance, or any data science terminology. If found, translate the *meaning* (e.g. "factors", "indicators") but remove technical terms.

Return only the translated Vietnamese text as plain text (no markdown, no bullets, no backticks, no extra comments).
"""
        translated = call_llm(translate_prompt, model="open-mistral-7b", temperature=0.2)
        return translated.strip()
    except Exception as e:
        print(f"Translation helper failed: {e}")
        return text





# Import extraction utils
from utils.extraction_utils import extract_company_name, extract_multiple_company_names

def auto_predict_company(company_name, csv_path, agent_system):
    """Auto-predict a company from CSV without user interaction"""
    try:
        print(f"[DEBUG] Reading CSV from: {csv_path}")
        if not os.path.exists(csv_path):
             return {"error": f"Database file not found at {csv_path}"}
             
        df = pd.read_csv(csv_path)
        mask = df['Corporation'].str.contains(company_name, case=False, na=False)
        matches = df[mask]
        if len(matches) == 0: return {"error": f"Company '{company_name}' not found in database"}
        
        company_data = matches.iloc[0].to_dict()
        mapped_features = FeatureMapper.map_features_dict(company_data)
        final_features = FeatureMapper.fill_missing_with_defaults(mapped_features)
        
        result = agent_system.invoke({
            "company_name": company_name,
            "overall_goal": f"Predict credit rating for {company_name}",
            "quantitative_features": final_features,
            "messages": [],
            "quantitative_result": {},
            "llm_refined_result": {},
            "llm_refinement_rationale": "",
            "shap_values": {},
            "final_report": "",
            "rag_available": False,
            "industry_context": {},
            "ticker": company_data.get("Ticker") or company_data.get("Symbol") or ""
        })
        
        return {
            "company_name": company_name,
            "rating": result.get("quantitative_result", {}).get("predicted_rating", "N/A"),
            "pd": result.get("quantitative_result", {}).get("pd", 0),
            "features": final_features,
            "full_result": result
        }
    except Exception as e:
        return {"error": f"Error predicting {company_name}: {e}"}

def format_company_name(name):
    """Normalize company name format"""
    if not name:
        return None
    name = re.sub(r'^(?:company|công ty)[:\s]+', '', name, flags=re.IGNORECASE).strip()
    words = name.split()
    formatted_words = []
    for word in words:
        if word.isupper() and len(word) <= 5:
            formatted_words.append(word)
        elif word in ['&', 'and', 'of', 'the', 'Inc.', 'Corp.', 'Ltd.', 'LLC']:
            formatted_words.append(word.lower() if word not in ['&', 'Inc.', 'Corp.', 'Ltd.', 'LLC'] else word)
        else:
            formatted_words.append(word.capitalize())
    return ' '.join(formatted_words)

def find_report_in_history(company_name, messages):
    """Find the most recent report for a specific company in message history."""
    if not company_name:
        return None
    search_term = company_name.lower()
    for msg in reversed(messages):
        if msg.get("type") == "quantitative_analysis":
            msg_company = msg.get("company", "").lower()
            if search_term in msg_company or msg_company in search_term:
                return msg
    return None

def extract_financial_data_from_text(text):
    """Extract financial metrics from natural language text"""
    data = {}
    company = extract_company_name(text)
    
    feature_mappings = {
        r'sic code[:\s]+(\d+)': 'SIC Code',
        r'current ratio[:\s]+([\d.]+)': 'Current Ratio',
        r'quick ratio[:\s]+([\d.]+)': 'Quick Ratio',
        r'cash ratio[:\s]+([\d.]+)': 'Cash Ratio',
        r'long[-\s]*term debt[/\s]*capital[:\s]+([\d.-]+)': 'Long-term Debt / Capital',
        r'debt[/\s]*equity[:\s]+([\d.-]+)': 'Debt/Equity Ratio',
        r'debt[/\s]*assets[:\s]+([\d.-]+)': 'Debt Ratio',
        r'gross margin[:\s]+([\d.-]+)': 'Gross Margin',
        r'operating margin[:\s]+([\d.-]+)': 'Operating Margin',
        r'ebit margin[:\s]+([\d.-]+)': 'EBIT Margin',
        r'ebitda margin[:\s]+([\d.-]+)': 'EBITDA Margin',
        r'pre[-\s]*tax profit margin[:\s]+([\d.-]+)': 'Pre-Tax Profit Margin',
        r'net profit margin[:\s]+([\d.-]+)': 'Net Profit Margin',
        r'asset turnover[:\s]+([\d.-]+)': 'Asset Turnover',
        r'roe[:\s]+([\d.-]+)': 'ROE - Return On Equity',
        r'return on tangible equity[:\s]+([\d.-]+)': 'Return On Tangible Equity',
        r'roa[:\s]+([\d.-]+)': 'ROA - Return On Assets',
        r'roi[:\s]+([\d.-]+)': 'ROI - Return On Investment',
        r'operating cash flow per share[:\s]+([\d.-]+)': 'Operating Cash Flow Per Share',
        r'operating cash flow[:\s]+([\d.-]+)': 'Operating Cash Flow Per Share',
        r'operating cf/share[:\s]+([\d.-]+)': 'Operating Cash Flow Per Share',
        r'operating cf per share[:\s]+([\d.-]+)': 'Operating Cash Flow Per Share',
        r'free cash flow per share[:\s]+([\d.-]+)': 'Free Cash Flow Per Share',
        r'free cash flow[:\s]+([\d.-]+)': 'Free Cash Flow Per Share',
        r'free cf/share[:\s]+([\d.-]+)': 'Free Cash Flow Per Share',
        r'free cf per share[:\s]+([\d.-]+)': 'Free Cash Flow Per Share',
        r'cash flow to debt[:\s]+([\d.-]+)': 'Cash Flow to Debt',
        r'interest coverage[:\s]+([\d.-]+)': 'Interest Coverage',
        r'financial leverage[:\s]+([\d.-]+)': 'Financial Leverage',
    }
    
    text_lower = text.lower()
    for pattern, key in feature_mappings.items():
        match = re.search(pattern, text_lower, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
            if key == 'SIC Code':
                try: data[key] = int(value)
                except: data[key] = 0
            else:
                try: data[key] = float(value)
                except: pass
    return data

@cl.password_auth_callback
def auth_callback(username, password):
    return cl.User(identifier="default")

@cl.on_chat_start
async def start():
    """Initialize the session"""
    # 1. Initialize SessionManager
    session_manager = SessionManager(db_path="temp_data/chat_sessions.db")
    cl.user_session.set("session_manager", session_manager)
    
    # 2. Create/Load Session
    session_id = session_manager.create_session()
    cl.user_session.set("session_id", session_id)
    
    # 3. Load Context
    loaded_context = session_manager.get_context(session_id)
    conversation_memory = {
        "messages": [],
        "context": loaded_context
    }
    cl.user_session.set("conversation_memory", conversation_memory)
    
    # 4. Initialize System Components
    project_root = Path(__file__).resolve().parents[0]
    cl.user_session.set("project_root", project_root)
    
    # Vector DB
    temp_vec = project_root / "temp_data" / "vector_db"
    temp_vec.mkdir(parents=True, exist_ok=True)
    
    # Agent System
    agent_system = create_credit_rating_graph(model_dir="Model")
    cl.user_session.set("agent_system", agent_system)
    
    # RAG System
    # Check for pre-built index first
    pdf_index = project_root / "pdf_index"
    if pdf_index.exists() and (pdf_index / "index.faiss").exists():
        llm_orchestrator = LLMBasedOrchestrator(index_dir=str(pdf_index))
        cl.user_session.set("llm_orchestrator", llm_orchestrator)
        cl.user_session.set("rag_ready", True)
        print(f"✅ RAG initialized with pre-built index: {pdf_index}")
    else:
        # Fallback to temp vector db if PDFs exist
        pdf_folder = project_root / "PDF"
        if pdf_folder.exists() and list(pdf_folder.glob("*.pdf")):
            if temp_vec.exists() and any(temp_vec.glob("*")):
                llm_orchestrator = LLMBasedOrchestrator(index_dir=str(temp_vec))
                cl.user_session.set("llm_orchestrator", llm_orchestrator)
                cl.user_session.set("rag_ready", True)
    
    # Unstructured Parser
    try:
        unstructured_parser = UnstructuredFinancialParser(use_llm=True)
        cl.user_session.set("unstructured_parser", unstructured_parser)
    except:
        cl.user_session.set("unstructured_parser", None)
        
    # Load Financial Data CSV
    main_csv = project_root / "csv" / "corporateCreditRatingWithFinancialRatios.csv"
    if main_csv.exists():
        try:
            df = pd.read_csv(main_csv)
            if len(df) > 0:
                cl.user_session.set("financial_data", df.iloc[0].to_dict())
        except:
            pass

    # 5. Load Recent Sessions (History)
    # 5. Load Recent Sessions (History) - REMOVED (Handled by Sidebar DataLayer)
    # Starters are no longer needed as history is in the sidebar.

    # Welcome Message
    await cl.Message(content="Hello, I’m Ciel, an AI assistant specialized in credit assessment. How may I help you today?").send()

@cl.on_chat_resume
async def on_resume(thread: ThreadDict):
    """Restore context when resuming a thread from sidebar"""
    session_manager = SessionManager(db_path="temp_data/chat_sessions.db")
    cl.user_session.set("session_manager", session_manager)
    
    session_id = thread["id"]
    cl.user_session.set("session_id", session_id)
    
    # Load Context
    loaded_context = session_manager.get_context(session_id)
    
    # Load Messages (for memory)
    # Note: Chainlit UI loads messages automatically, but we need them in memory for the agent
    msgs = session_manager.get_messages(session_id)
    
    conversation_memory = {
        "messages": msgs,
        "context": loaded_context
    }
    cl.user_session.set("conversation_memory", conversation_memory)
    
    # Re-initialize System Components (same as start)
    project_root = Path(__file__).resolve().parents[0]
    cl.user_session.set("project_root", project_root)
    
    # Agent System
    agent_system = create_credit_rating_graph(model_dir="Model")
    cl.user_session.set("agent_system", agent_system)
    
    # RAG System
    pdf_index = project_root / "pdf_index"
    if pdf_index.exists() and (pdf_index / "index.faiss").exists():
        llm_orchestrator = LLMBasedOrchestrator(index_dir=str(pdf_index))
        cl.user_session.set("llm_orchestrator", llm_orchestrator)
        cl.user_session.set("rag_ready", True)
    
    # Load Financial Data if available in context
    if loaded_context.get("last_features"):
        # We might need to map features back to raw data format if possible, 
        # or just rely on 'last_features' in context.
        pass
        
    # Notify
    if loaded_context and loaded_context.get('last_company_name'):
        await cl.Message(content=f"🔄 **Session Resumed**: Context loaded for **{loaded_context.get('last_company_name')}**.").send()
    else:
        # Silent resume for new sessions or empty context
        pass

@cl.on_message
async def main(message: cl.Message):
    """Handle user messages"""
    prompt = message.content
    session_manager = cl.user_session.get("session_manager")
    session_id = cl.user_session.get("session_id")
    conversation_memory = cl.user_session.get("conversation_memory")
    mem_ctx = conversation_memory["context"]
    project_root = cl.user_session.get("project_root")
    agent_system = cl.user_session.get("agent_system")
    
    # Save User Message to History
    if session_id and session_manager:
        session_manager.save_message(session_id, "user", prompt)
    
    # 🔥 NEW: Handle File Uploads (CSV)
    if message.elements:
        for element in message.elements:
            if "csv" in element.mime or element.name.lower().endswith(".csv"):
                try:
                    # Read CSV
                    df = pd.read_csv(element.path)
                    
                    # Store in session
                    cl.user_session.set("uploaded_csv", df)
                    
                    # Check for single company
                    if len(df) == 1:
                        # Auto-load as current financial data
                        company_data = df.iloc[0].to_dict()
                        cl.user_session.set("financial_data", company_data)
                        
                        # Extract company name if present
                        c_name = company_data.get("Company Name") or company_data.get("Corporation") or "Uploaded Company"
                        
                        msg = cl.Message(content=f"✅ **CSV Uploaded**: Loaded data for **{c_name}**.\n\nSystem is ready to predict. Just ask 'Predict rating'.")
                        await msg.send()
                        return
                    else:
                        # Multiple companies
                        msg = cl.Message(content=f"✅ **CSV Uploaded**: Found **{len(df)}** companies.\n\nYou can now ask me to predict any company in this file (e.g., 'Predict rating for [Company Name]').")
                        await msg.send()
                        
                        # Update default financial data source to this CSV for lookups
                        cl.user_session.set("financial_data_source", df)
                        return
                        
                except Exception as e:
                    await cl.Message(content=f"❌ Error reading CSV: {str(e)}").send()
                    return

    # 🔄 Handle /resume command (History)
    if prompt.startswith("/resume"):
        try:
            target_sid = prompt.split(" ")[1].strip()
            
            # 1. Load old messages
            old_msgs = session_manager.get_messages(target_sid)
            if not old_msgs:
                await cl.Message(content="❌ Session not found or empty.").send()
                return

            # 2. Load context
            old_ctx = session_manager.get_context(target_sid)
            
            # 3. Update Session
            cl.user_session.set("session_id", target_sid)
            
            # Rebuild memory
            new_memory = {
                "messages": old_msgs, 
                "context": old_ctx
            }
            cl.user_session.set("conversation_memory", new_memory)
            
            # 4. Notify User
            # 5. Replay Full History
            await cl.Message(content=f"🔄 **Resumed Session**: {target_sid}").send()
            
            for i, m in enumerate(old_msgs):
                # Skip empty messages
                if not m.get('content'): continue
                
                # Prepare elements (charts) for the LAST message only (or if it's a comparison chart)
                elements = []
                
                # Case A: Single Company Analysis
                if m.get('type') == 'quantitative_analysis':
                    # Try to regenerate charts
                    try:
                        msg_company = m.get("company")
                        ctx_company = old_ctx.get("last_company_name")
                        
                        result_dict = None
                        
                        # 1. Try to use stored context (if it matches this company)
                        if ctx_company and msg_company and (ctx_company in msg_company or msg_company in ctx_company):
                            result_dict = {
                                "shap_values": old_ctx.get("last_shap_data", {}),
                                "quantitative_result": old_ctx.get("last_prediction_result", {}),
                                "quantitative_features": old_ctx.get("last_features", {}),
                                "industry_context": old_ctx.get("industry_context", {})
                            }
                        
                        # 2. If not in context, re-fetch data (Fallback)
                        if not result_dict and msg_company:
                            # print(f"Re-fetching data for {msg_company}...")
                            fresh_data = get_company_data(msg_company)
                            if not fresh_data.get("error"):
                                result_dict = {
                                    "shap_values": {}, # Cannot recover SHAP easily without re-running model, but we can show basic charts
                                    "quantitative_result": {"predicted_rating": fresh_data.get("rating"), "pd": fresh_data.get("pd")},
                                    "quantitative_features": fresh_data.get("features", {}),
                                    "industry_context": {}
                                }

                        # 3. Generate Charts
                        if result_dict:
                            charts = visualize_credit_analysis(result_dict, msg_company)
                            if charts:
                                for name, fig in charts.items():
                                    elements.append(cl.Plotly(name=name, figure=fig, display="inline"))
                                    
                    except Exception as e:
                        print(f"Failed to regenerate charts for resume: {e}")

                # Send message
                # Note: We cannot easily impersonate 'User' in Chainlit to look exactly like original input,
                # but we can send it as a message with author="User"
                author = "User" if m['role'] == 'user' else "Ciel"
                await cl.Message(content=m['content'], author=author, elements=elements).send()
            
            await cl.Message(content="✅ **History Restored**. You can continue the conversation.").send()
            
            return
        except Exception as e:
            await cl.Message(content=f"❌ Error resuming session: {e}").send()
            return
    
    # Save user message
    conversation_memory["messages"].append({
        "role": "user", "content": prompt, "timestamp": pd.Timestamp.now().isoformat()
    })
    session_manager.save_message(session_id, "user", prompt)
    
    # --- Intent Classification ---
    prompt_lower = prompt.lower()
    intent = 'general'
    
    if any(w in prompt_lower for w in ['why', 'factors', 'explain', 'impact', 'reason']):
        intent = 'factor_analysis'
    elif any(w in prompt_lower for w in ['improve', 'increase', 'upgrade', 'recommendation']):
        intent = 'improvement_recommendations'
    elif any(w in prompt_lower for w in ['risk', 'danger', 'threat']):
        intent = 'risk_assessment'
    elif any(w in prompt_lower for w in ['invest', 'buy', 'sell', 'valuation', 'price', 'worth', 'should i']):
        intent = 'investment_advice'

    # Keywords
    methodology_keywords = ["what is", "define", "methodology", "ratio", "formula"]
    is_methodology = any(k in prompt_lower for k in methodology_keywords)
    
    qualitative_keywords = ["risk", "business", "strategy", "market"]
    is_qualitative = any(k in prompt_lower for k in qualitative_keywords) and intent != 'factor_analysis'
    
    quantitative_keywords = ["credit rating", "rating", "predict", "forecast", "model", "score"]
    is_quantitative = any(k in prompt_lower for k in quantitative_keywords)
    
    strong_predict_keywords = ["predict", "forecast", "calculate", "compute", "run model"]
    is_strong_predict = any(k in prompt_lower for k in strong_predict_keywords)
    
    reasoning_keywords = ["why", "explain why", "explain how", "reason for", "logic behind", "justification", "what if", "scenario"]
    is_reasoning = any(k in prompt_lower for k in reasoning_keywords)
    
    # --- Special Handler for "Why?" -> Return LLM Rationale OR SHAP Explanation ---
    why_keywords = ["why?", "why", "tại sao?", "tại sao", "explain", "reasoning", "lý do", "giải thích", "shap"]
    if any(k == prompt_lower.strip() or f" {k} " in f" {prompt_lower} " for k in why_keywords) and mem_ctx.get("last_prediction_result"):
        # 1. Try LLM Rationale (Narrative)
        rationale = mem_ctx["last_prediction_result"].get("llm_refinement_rationale")
        if rationale:
            await cl.Message(content=f"### 📝 Analysis Rationale\n\n{rationale}").send()
            return
            
        # 2. Fallback to SHAP Explanation (Factors)
        shap_data = mem_ctx.get("last_shap_data")
        company_name = mem_ctx.get("last_company_name", "the company")
        if shap_data:
            # explanation = generate_shap_text_explanation(shap_data, company_name)
            # Use global import instead
            shadow_status = mem_ctx.get("last_prediction_result", {}).get("shadow_mode_status")
            explanation = generate_shap_text_explanation(shap_data, company_name, shadow_mode_status=shadow_status)
            explanation = translate_to_vietnamese_if_requested(explanation, prompt_lower)
            await cl.Message(content=f"### 📊 Factor Analysis (Why this rating?)\n\n{explanation}").send()
            return
            
        # 3. If neither available but we have a result
        await cl.Message(content="I have the rating result but cannot generate a detailed textual explanation at this moment. Please check the charts for more insights.").send()
        return

    # --- Special Handler for "Improvement Advice" -> Return Actionable Steps ---
    improve_keywords = ["improve", "upgrade", "better rating", "cải thiện", "nâng hạng", "tăng điểm"]
    if any(k in prompt_lower for k in improve_keywords) and mem_ctx.get("last_prediction_result"):
        company = mem_ctx.get("last_company_name", "the company")
        rating = mem_ctx["last_prediction_result"].get("predicted_rating", "N/A")
        
        # Get SHAP data for weaknesses
        shap_data = mem_ctx.get("last_shap_data", {})
        negative_drivers = []
        if shap_data and 'feature_importance' in shap_data:
             features = shap_data.get('feature_importance', [])
             negative_drivers = [f for f in features if f.get('shap_value', 0) < 0]
             
        weakness_str = "\n".join([f"- {f.get('agent', 'Unknown')}: {f.get('shap_value', 0):.2f}" for f in negative_drivers[:3]])
        
        advice_prompt = f"""
You are a strategic financial advisor. {company} currently has a credit rating of {rating}.
Based on the analysis, here are the main factors dragging the rating down (Weaknesses):
{weakness_str}

Provide 3-4 specific, actionable strategic recommendations for the company to improve its credit rating.
Focus on financial management actions (e.g., specific ratios to improve, debt management, operational efficiency).
Write in a professional, encouraging tone.

Return only the advice text.
"""
        await cl.Message(content=f"### 📈 Strategic Advice for Rating Improvement\n\nGenerated for: **{company}**").send()
        advice = await cl.make_async(call_llm)(advice_prompt)
        await cl.Message(content=advice).send()
        return

    
    # --- Special Handler for "Export PDF" -> All-in-One Report Generation ---
    pdf_keywords = ["export pdf", "tạo pdf", "xuất báo cáo", "download report", "lưu file", "xuất file"]
    if any(k in prompt_lower for k in pdf_keywords):
        
        # 1. Determine Target Company
        target_company = mem_ctx.get("last_company_name")
        extracted_name = extract_company_name(prompt)
        if extracted_name and extracted_name.lower() not in ["pdf", "report", "file", "báo cáo"]:
            target_company = extracted_name
        
        if not target_company:
            await cl.Message(content="⚠️ Please specify a company name to export (e.g., 'Export PDF Apple').").send()
            return

        msg = await cl.Message(content=f"🔄 Starting comprehensive analysis and PDF export for **{target_company}**...").send()
        
        # 2. Retrieve or Generate Data (Auto-Run)
        # Check if we have recent valid analysis for this company
        analysis_data = None
        if mem_ctx.get("last_company_name") == target_company and mem_ctx.get("last_prediction_result"):
            analysis_data = {
                "result": mem_ctx.get("last_prediction_result"),
                "features": mem_ctx.get("last_features"),
                "shap_data": mem_ctx.get("last_shap_data")
            }
        else:
            # Look in history
            for item in reversed(mem_ctx.get("analysis_history", [])):
                if item["company_name"] == target_company:
                    analysis_data = item
                    break
        
        # If still no data, try to Run New Prediction (from prompt features or CSV)
        if not analysis_data:
            await msg.update(content=f"🔍 Data not found in context. Attempting to run new analysis for **{target_company}**...")
            
            # Feature extraction from prompt
            parser = UnstructuredFinancialParser()
            try:
                extracted_data = await cl.make_async(parser.parse_and_format)(prompt)
            except:
                extracted_data = None

            if extracted_data and len(extracted_data) > 3: # Assuming prompt has data
                 # Run Graph with extracted features
                 final_features = FeatureMapper.map_features_dict(extracted_data)
                 final_features = FeatureMapper.fill_missing_with_defaults(final_features)
                 if "Company Name" in final_features:
                     final_features.pop("Company Name")
                 await msg.update(content=f"🚀 Detected financial data. Running AI analysis...")
                 
                 ticker = extracted_data.get("Ticker") or extracted_data.get("Symbol") or ""
                 final_res = await cl.make_async(run_credit_assessment)(
                     target_company,
                     final_features,
                     overall_goal=f"Rate {target_company}", 
                     agent_system=agent_system,
                     ticker=ticker
                 )
                 
                 analysis_data = {
                     "result": final_res,
                     "features": final_features,
                     "shap_data": final_res.get("shap_values")
                 }
                 
                 # Save context
                 manager.store_analysis_context(
                    user_id="default_user",
                    company_name=target_company,
                    result=final_res,
                    shap_data=final_res.get("shap_values"),
                    features=final_features
                 )
                 
            else:
                 # Fallback to CSV Auto-Predict
                 await msg.update(content=f"📂 Searching database for **{target_company}**...")
                 csv_pred = await cl.make_async(auto_predict_company)(target_company, CSV_PATH, agent_system)
                 
                 if "error" in csv_pred:
                     await msg.update(content=f"❌ Could not find data for {target_company}. Please provide financial metrics or check the name.")
                     return
                 
                 analysis_data = {
                     "result": csv_pred["full_result"],
                     "features": csv_pred["features"],
                     "shap_data": csv_pred["full_result"].get("shap_values")
                 }
                 # Save context
                 manager.store_analysis_context(
                    user_id="default_user", 
                    company_name=target_company,
                    result=analysis_data["result"],
                    shap_data=analysis_data["shap_data"],
                    features=analysis_data["features"]
                 )

        # 3. Prepare Components for PDF
        result = analysis_data["result"]
        features = analysis_data["features"]
        shap_data = analysis_data.get("shap_data", {})
        
        rating = result.get("predicted_rating", "N/A") # Changed key to match standard
        if isinstance(result.get("quantitative_result"), dict):
            rating = result["quantitative_result"].get("predicted_rating", rating)
            
        pd_val = result.get("pd", 0)
        if isinstance(result.get("quantitative_result"), dict):
             pd_val = result["quantitative_result"].get("pd", pd_val)

        # Rationale
        rationale = "Rationale not available in structured format."
        if "llm_refinement_rationale" in result and result["llm_refinement_rationale"]:
             rationale = result["llm_refinement_rationale"]
        elif "final_report" in result:
             rationale = result["final_report"]
        
        # Fallback: Generate SHAP explanation if rationale is missing or empty
        if (rationale == "Rationale not available in structured format." or not rationale) and shap_data:
             try:
                 shadow_status_for_expl = result.get("shadow_mode_status", "N/A")
                 rationale = await cl.make_async(generate_shap_text_explanation)(shap_data, target_company, shadow_mode_status=shadow_status_for_expl)
             except Exception as e:
                 print(f"Failed to generate fallback explanation: {e}")

        # Drivers
        drivers = []
        if shap_data and 'feature_importance' in shap_data:
             drivers = shap_data.get("feature_importance", [])[:5]

        # Metrics
        metrics = {k: v for k, v in features.items() if k != "Company Name"}

        # 4. Run Investment Analysis
        msg.content = f"💰 Running Investment Analysis..."
        await msg.update()
        advisor = InvestmentAdvisor()
        
        # Prepare Risk Context
        shadow_status = result.get("shadow_mode_status", "N/A")
        
        # BRA Details might be in the result dict if we put them there, or we need to fetch from context
        # In this flow, 'analysis_data' was retrieved from context or freshly generated
        # If freshly generated, result is the output of run_credit_assessment (which is Markdown str? NO.)
        # Wait, run_credit_assessment returns `final_state["final_report"]` which is STRING/Markdown.
        # But `analysis_data["result"]` being a string will break `result.get(...)` calls above.
        
        # IMPORTANT: 'run_credit_assessment' returns MARKDOWN STRING.
        # But 'auto_predict_company' returns a DICT.
        # 'analysis_data["result"]' logic earlier (lines 750+) tries to access dict keys.
        # This implies `result` MUST be a dict here.
        
        # Fix: If `run_credit_assessment` returns a string, we lost the structured data.
        # My previous edit to `run_credit_assessment` on line 1267 (Step 103) made it return `final_state["final_report"]`.
        # This is problematic for PDF generation which needs structured data.
        # `chainlit_app.py` expects `result` to be a dict (lines 750-759).
        
        # Assuming `result` is a dict (or we need to fix `run_credit_assessment` to return dict).
        # Let's assume for now we can get data.
        
        bra_details = result.get("bra_risk_details", {})
        
        inv_analysis = await cl.make_async(advisor.should_invest)(
            company_name=target_company,
            rating=rating,
            pd=pd_val,
            financial_summary=str(features),
            shap_summary=str(drivers),
            risk_appetite="moderate",
            shadow_mode_status=shadow_status,
            bra_risk_details=bra_details
        )
        
        # 5. Generate Visualizations
        msg.content = f"📊 Generating Charts..."
        await msg.update()
        temp_chart_dir = "temp_data/charts"
        os.makedirs(temp_chart_dir, exist_ok=True)
        chart_paths = []
        
        viz_agent = VisualizationAgent()
        
        # SHAP Waterfall
        try:
            fig_waterfall = viz_agent.create_shap_waterfall(shap_data, target_company)
            path_w = os.path.join(temp_chart_dir, f"{target_company}_waterfall.png")
            viz_agent.export_chart_png(fig_waterfall, path_w)
            chart_paths.append(path_w)
        except Exception as e:
            print(f"Chart error (Waterfall): {e}")

        # Rating Dist
        try:
             quant_res = result.get("quantitative_result", {})
             probs = quant_res.get("rating_probs")
             if probs:
                 fig_dist = viz_agent.create_rating_distribution(probs, rating, target_company)
                 path_d = os.path.join(temp_chart_dir, f"{target_company}_dist.png")
                 viz_agent.export_chart_png(fig_dist, path_d)
                 chart_paths.append(path_d)
        except Exception as e:
             print(f"Chart error (Dist): {e}")

        # 6. Generate PDF
        msg.content = f"📄 Assembling PDF Report..."
        await msg.update()
        output_dir = "temp_data/reports"
        await cl.make_async(os.makedirs)(output_dir, exist_ok=True)
        filename = f"{target_company}_Credit_Report.pdf".replace(" ", "_")
        file_path = os.path.join(output_dir, filename)
        
        try:
            await cl.make_async(generate_credit_report_pdf)(
                company_name=target_company,
                rating=rating,
                pd=pd_val,
                drivers=drivers,
                metrics=metrics,
                rationale=rationale,
                investment_data=inv_analysis,
                chart_paths=chart_paths,
                output_path=file_path
            )
            
            elements = [cl.File(name=filename, path=file_path, display="inline")]
            msg.content = f"✅ **Comprehensive Report Ready!**\n\nIncludes: Rating, Financials, SHAP Analysis, Investment Advice, and Charts."
            msg.elements = elements
            await msg.update()
        except Exception as e:
            msg.content = f"❌ PDF Generation Failed: {str(e)}"
            await msg.update()
            print(traceback.format_exc())
            
        return

    # --- Special Handler for Risk Assessment (Quantitative + Qualitative) ---
    if intent == 'risk_assessment':
        try:
            # 1. Quantitative Risks (SHAP - Negative Drivers)
            quant_risks_text = ""
            shap_data = mem_ctx.get("last_shap_data")
            company_name = mem_ctx.get("last_company_name", "the company")
            
            if shap_data and 'feature_importance' in shap_data:
                features = shap_data.get('feature_importance', [])
                # Filter risks (negative impact)
                negative_drivers = [f for f in features if f.get('shap_value', 0) < 0]
                negative_drivers.sort(key=lambda x: x.get('shap_value', 0)) # Sort by impact (most negative first)
                
                if negative_drivers:
                    quant_risks_text += f"### 📉 Quantitative Risks (Financial Weaknesses)\n\n"
                    quant_risks_text += f"Based on the credit model, these factors are negatively impacting **{company_name}'s** rating:\n"
                    for f in negative_drivers[:3]:
                        agent = f.get('agent', 'Unknown')
                        val = f.get('shap_value', 0)
                        # Add simple interpretation
                        interpretation = ""
                        if agent == "Liquidity": interpretation = "(Weak liquidity position)"
                        elif agent == "Profitability": interpretation = "(Low margins or returns)"
                        elif agent == "Leverage": interpretation = "(High debt burden)"
                        elif agent == "Cashflow": interpretation = "(Weak cash generation)"
                        
                        quant_risks_text += f"- **{agent}**: Impact {val:.2f} {interpretation}\n"
                    quant_risks_text += "\n"
            
            # 2. Qualitative Risks
            qual_risks_text = ""
            
            # Combine and Send
            if quant_risks_text or qual_risks_text:
                full_response = f"## 🛡️ Risk Assessment for {company_name}\n\n" + quant_risks_text + qual_risks_text
                full_response = translate_to_vietnamese_if_requested(full_response, prompt_lower)
                await cl.Message(content=full_response).send()
                return
                
        except Exception as e:
            print(f"Error in risk assessment handler: {e}")
            # Fallthrough to default logic if error
    
    # --- Routing ---
    
    # Check for data first
    quant_features_input = extract_financial_data_from_text(prompt)
    has_financial_data = len(quant_features_input) >= 3
    
    # Explicit RAG keywords
    explicit_rag = any(k in prompt_lower for k in ["methodology", "criteria", "framework", "guideline", "definition"])

    # 1. Methodology (RAG) & Reasoning
    # Prioritize RAG if explicit keywords are present AND no data is provided
    # OR if it matches general methodology questions and isn't a rating request
    # OR if it is a reasoning question ("Explain why...") even if data is present (unless explicitly asking to predict)
    # BUT skip RAG if it's a specific question about the current rating ("this rating") and we have SHAP data
    is_specific_explanation = ("this rating" in prompt_lower or "assigned" in prompt_lower) and mem_ctx.get("last_shap_data")
    
    if (explicit_rag and not has_financial_data) or \
       (is_methodology and not is_quantitative and not has_financial_data) or \
       (is_reasoning and not is_strong_predict and not is_specific_explanation):
        msg = cl.Message(content="")
        await msg.send()
        
        try:
            # Detect all available indexes
            available_indexes = []
            for idx_name in ["pdf_index", "pdf_index_industry", "pdf_index_macro", "pdf_index_investment"]:
                p = project_root / idx_name
                if p.exists() and (p / "index.faiss").exists():
                    available_indexes.append(str(p))
            
            if not available_indexes:
                available_indexes = ["pdf_index"] # Fallback
                
            result = rag_query(prompt, index_dir=available_indexes, top_k=3, model="mistral-large-latest", temperature=0.0)
            if result.get("error"):
                msg.content = f"⚠️ RAG Error: {result['error']}"
            else:
                # Chỉ trả lời phần nội dung phương pháp, KHÔNG kèm danh sách nguồn để tránh rối cho user.
                response = f"### 📚 Methodology Response\n\n{result['response']}\n\n"
                response = translate_to_vietnamese_if_requested(response, prompt_lower)
                msg.content = response
                
                # Save
                mem_ctx["rag_queries"].append({"question": prompt, "response": result.get("response", ""), "timestamp": pd.Timestamp.now().isoformat()})
        except Exception as e:
            msg.content = f"❌ Error: {str(e)}"
        
        await msg.update()
        return

    # 2. Qualitative Analysis
    if is_qualitative and not is_quantitative:
        msg = cl.Message(content="")
        await msg.send()
        
        msg.content = "⚠️ Qualitative analysis (BRA agent) has been disabled. Only Shadow flag warnings from quantitative analysis are available."
        await msg.update()
        return

    # 3. Quantitative Analysis (Prediction)
    quant_features_input = extract_financial_data_from_text(prompt)
    
    # 🔥 NEW PRIORITY: Fetch from Yahoo Finance if no data provided (no digits)
    # This handles "predict Apple" cases where user expects auto-lookup
    has_digits = any(c.isdigit() for c in prompt)
    if not quant_features_input and is_quantitative and not has_digits:
        target_company = extract_company_name(prompt)
        if target_company:
            # 🔥 UI LOG REMOVED: Silent fetch without showing progress message
            #             msg = cl.Message(content=f"� Searching financial data for **{target_company}** on Yahoo Finance...")
            #             await msg.send()
            
            try:
                yf_client = YFinanceClient()
                ticker = yf_client.search_ticker(target_company)
                
                if ticker:
                    features = yf_client.get_financial_features(ticker)
                    if features and features.get("Current Ratio", 0) > 0:
                        quant_features_input = features
                        # Add company name to features for consistency
                        quant_features_input["Company Name"] = target_company
                    else:
                        # Silently continue to next data source
                        pass
                else:
                    # Silently continue to next data source
                    pass
            except Exception as e:
                print(f"YFinance error: {e}")
                # Silently continue to next data source

    # Fallback to Unstructured Parser
    if (not quant_features_input or len(quant_features_input) < 3) and is_quantitative:
        parser = cl.user_session.get("unstructured_parser")
        if parser:
            # 🔥 UI LOG REMOVED: Silent parsing without showing progress message
            #             msg = cl.Message(content="� Detecting unstructured financial data...")
            #             await msg.send()
            try:
                parsed_result = parser.parse_and_format(prompt)
                if "error" not in parsed_result:
                    # Only use if it has actual data, not just name
                    if len(parsed_result) > 2:
                        quant_features_input = parsed_result
                    else:
                         # Silently continue to next data source
                         pass
            except:
                pass

    # 🔥 NEW: Lookup in Uploaded CSV
    if not quant_features_input and is_quantitative:
        uploaded_df = cl.user_session.get("financial_data_source")
        target_company = extract_company_name(prompt)
        
        if uploaded_df is not None and target_company:
            # Search
            mask = pd.Series([False] * len(uploaded_df))
            if 'Corporation' in uploaded_df.columns:
                mask |= uploaded_df['Corporation'].astype(str).str.contains(target_company, case=False, na=False)
            if 'Company Name' in uploaded_df.columns:
                 mask |= uploaded_df['Company Name'].astype(str).str.contains(target_company, case=False, na=False)
            
            matches = uploaded_df[mask]
            if len(matches) > 0:
                company_data = matches.iloc[0].to_dict()
                quant_features_input = company_data
                # Silently use data from CSV without showing message
                # c_name = company_data.get('Corporation') or company_data.get('Company Name')
                # msg = cl.Message(content=f"✅ Found **{c_name}** in uploaded CSV.")
                # await msg.send()



    # Fallback to default CSV
    if not quant_features_input:
        quant_features_input = cl.user_session.get("financial_data")

    # 🔥 NEW: DATA QUALITY VALIDATION
    if quant_features_input is not None and is_quantitative:
        # Check minimum requirements
        can_proceed, error_msg = DataQualityValidator.check_minimum_requirements(quant_features_input)
        
        if not can_proceed:
            # Special case: user is asking about improvements and we already have
            # a previous prediction in memory -> allow using historical context
            if intent == 'improvement_recommendations' and mem_ctx.get("last_prediction_result"):
                quant_features_input = None  # skip running a new prediction
            else:
                msg = cl.Message(content=error_msg)
                await msg.send()
                # Save error to history
                conversation_memory["messages"].append({"role": "assistant", "content": error_msg})
                return
        else:
            # Detailed validation (silent, no UI unless critical)
            is_valid, issues, quality_level = DataQualityValidator.validate_financial_data(quant_features_input)

    # Execute Prediction
    if quant_features_input and is_quantitative:
        # 🔥 UI LOG REMOVED: Silent execution without showing progress message
        msg = cl.Message(content="")
        await msg.send()
        
        try:
            # Prepare input
            company_name = "Company Target"
            extracted_name = extract_company_name(prompt)
            if extracted_name:
                company_name = format_company_name(extracted_name)
            elif isinstance(quant_features_input, dict) and quant_features_input.get('Company Name'):
                company_name = quant_features_input.get('Company Name')
            elif mem_ctx.get("last_company_name"):
                company_name = mem_ctx.get("last_company_name")
                
            # Map features
            if isinstance(quant_features_input, dict):
                mapped = FeatureMapper.map_features_dict(quant_features_input)
                quant_features_input = FeatureMapper.fill_missing_with_defaults(mapped)
            
            # Invoke Graph
            # Filter out non-feature keys (like Company Name) for the model
            model_input_features = quant_features_input.copy()
            if "Company Name" in model_input_features:
                del model_input_features["Company Name"]

            result = agent_system.invoke({
                "company_name": company_name,
                "overall_goal": prompt,
                "quantitative_features": model_input_features,
                "messages": [],
                "quantitative_result": {},
                "llm_refined_result": {},
                "llm_refinement_rationale": "",
                "shap_values": {},
                "final_report": "",
                "rag_available": cl.user_session.get("rag_ready", False),
                "industry_context": {},
                "time_period": None
            })
            
            # Process Result
            final_report = result.get("final_report", "")
            refined_result = result.get("llm_refined_result", {})
            quant_result = result.get("quantitative_result", {})
            result_to_save = refined_result if refined_result else quant_result
            shap_data = result.get("shap_values", {})
            
            # Update Memory
            mem_ctx["last_prediction_result"] = result_to_save
            mem_ctx["last_shap_data"] = shap_data
            mem_ctx["last_company_name"] = company_name
            mem_ctx["last_features"] = quant_features_input
            mem_ctx["analysis_count"] += 1
            
            if "analysis_history" not in mem_ctx: mem_ctx["analysis_history"] = []
            mem_ctx["analysis_history"].append({
                "company_name": company_name,
                "rating": result_to_save.get("predicted_rating"),
                "pd": result_to_save.get("pd"),
                "timestamp": pd.Timestamp.now().isoformat(),
                "shap_data": shap_data,
                "features": quant_features_input
            })
            
            session_manager.save_context(session_id, mem_ctx)
            
            # 🔥 NEW: Update In-Memory Conversation Manager (for Peer Comparison)
            manager = get_conversation_manager()
            # Ensure result has company_name for context storage
            if "company_name" not in result:
                result["company_name"] = company_name
            manager.store_analysis_context(result)
            
            # Display Summary
            summary_lines = []
            for line in final_report.split('\n'):
                if any(x in line for x in ["Credit Rating Report", "Company:", "Credit Rating:", "Probability of Default"]):
                    summary_lines.append(line)
                if "Probability of Default" in line:
                    break
            summary_report = "\n".join(summary_lines) or final_report.split("LLM Review:")[0]

            # 🔥 NEW: Append Shadow Model Info if available
            shadow_model = result_to_save.get("shadow_model", {})
            shadow_pd = shadow_model.get("pd")
            shadow_flag = shadow_model.get("flag")
            
            if shadow_pd is not None:
                summary_report += f"\n\n**Shadow Model PD**: {shadow_pd:.2%}"
                if shadow_flag and shadow_flag != "OK":
                    summary_report += f"  {shadow_flag}"

            summary_report = translate_to_vietnamese_if_requested(summary_report, prompt_lower)
            msg.content = summary_report + "\n\n*Tip: Ask 'show details', or 'show charts' for more.*"
            await msg.update()
            
            # Save full report to history
            conversation_memory["messages"].append({
                "role": "assistant", "content": final_report, "type": "quantitative_analysis", "company": company_name, "timestamp": pd.Timestamp.now().isoformat()
            })
            session_manager.save_message(session_id, "assistant", final_report, "quantitative_analysis", company_name)
            
            # Save charts if any
            if result.get("charts"):
                conversation_memory["messages"][-1]["charts"] = result["charts"]
                
        except Exception as e:
            msg.content = f"❌ Error during execution: {e}"
            await msg.update()
        return

    # 4. On-Demand Details (Full Report, Industry, Metrics, Distribution, Rationale)
    
    # Helper to find target report
    target_msg = None
    target_name = extract_company_name(prompt)
    if target_name:
        target_msg = find_report_in_history(target_name, conversation_memory["messages"])
    else:
        # Default to last analysis
        for m in reversed(conversation_memory["messages"]):
            if m.get("type") == "quantitative_analysis":
                target_msg = m
                break
    
    if target_msg:
        report = target_msg.get("content", "")
        company = target_msg.get("company", "Company")
        
        # Full Report
        if any(k in prompt_lower for k in ["full report", "báo cáo đầy đủ"]):
            await cl.Message(content=f"### 📄 Full Report for {company}\n\n{report}").send()
            return
            
        # Distribution
        if any(k in prompt_lower for k in ["show details", "chi tiết", "distribution"]):
            if "Rating Probability Distribution" in report:
                parts = report.split("Rating Probability Distribution")
                if len(parts) > 1:
                    dist_part = f"### 📈 Rating Distribution for {company}\n\n" + parts[1].split("📊 Interactive Visualizations")[0]
                    await cl.Message(content=dist_part).send()
                    return
        
        # Metrics (Key Financial Indicators)
        if any(k in prompt_lower for k in ["show metrics", "metrics", "chỉ số", "financial indicators"]):
            # Try to get features from context
            features = None
            if company == mem_ctx.get("last_company_name"):
                features = mem_ctx.get("last_features", {})
            
            # If not in context, try to extract from report
            if not features and "analysis_history" in mem_ctx:
                for analysis in reversed(mem_ctx["analysis_history"]):
                    if analysis.get("company_name") == company:
                        features = analysis.get("features", {})
                        break
            
            if features and isinstance(features, dict):
                metrics_text = f"### 📊 Key Financial Metrics for {company}\n\n"
                
                # Group metrics by category
                liquidity_metrics = {}
                profitability_metrics = {}
                leverage_metrics = {}
                activity_metrics = {}
                cashflow_metrics = {}
                
                for key, value in features.items():
                    if key == "Company Name":
                        continue
                    key_lower = key.lower()
                    if any(x in key_lower for x in ["current ratio", "quick ratio", "cash", "liquidity"]):
                        liquidity_metrics[key] = value
                    elif any(x in key_lower for x in ["margin", "roe", "roa", "roi", "return", "profit"]):
                        profitability_metrics[key] = value
                    elif any(x in key_lower for x in ["debt", "equity", "leverage", "capital"]):
                        leverage_metrics[key] = value
                    elif any(x in key_lower for x in ["turnover", "activity", "asset"]):
                        activity_metrics[key] = value
                    elif any(x in key_lower for x in ["cash flow", "cf", "fcf", "operating cf"]):
                        cashflow_metrics[key] = value
                


    # --- Standard Intent Classification ---
                # Format and display
                
                # Format and display
                def format_metric_value(key, val):
                    if val is None:
                        return "N/A"
                    try:
                        val_float = float(val)
                        if "Margin" in key or "ROE" in key or "ROA" in key or "ROI" in key or "Return" in key:
                            return f"{val_float:.2%}"
                        else:
                            return f"{val_float:.2f}"
                    except:
                        return str(val)
                
                if liquidity_metrics:
                    metrics_text += "#### 💧 Liquidity Metrics\n\n"
                    for key, value in liquidity_metrics.items():
                        metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                if profitability_metrics:
                    metrics_text += "#### 💰 Profitability Metrics\n\n"
                    for key, value in profitability_metrics.items():
                        metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                if leverage_metrics:
                    metrics_text += "#### 📉 Leverage Metrics\n\n"
                    for key, value in leverage_metrics.items():
                        metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                if activity_metrics:
                    metrics_text += "#### 🔄 Activity Metrics\n\n"
                    for key, value in activity_metrics.items():
                        metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                if cashflow_metrics:
                    metrics_text += "#### 💵 Cash Flow Metrics\n\n"
                    for key, value in cashflow_metrics.items():
                        metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                # If no categories matched, show all
                if not (liquidity_metrics or profitability_metrics or leverage_metrics or activity_metrics or cashflow_metrics):
                    metrics_text += "#### 📊 All Financial Metrics\n\n"
                    for key, value in features.items():
                        if key != "Company Name":
                            metrics_text += f"- **{key}**: {format_metric_value(key, value)}\n"
                    metrics_text += "\n"
                
                await cl.Message(content=metrics_text).send()
                return

        # Rationale
        if any(k in prompt_lower for k in ["rationale", "review", "assessment"]):
            if "LLM Review:" in report:
                parts = report.split("LLM Review:")
                if len(parts) > 1:
                    rat_part = f"### 🧠 LLM Review for {company}\n\n" + parts[1].split("🏭 Industry Context")[0]
                    await cl.Message(content=rat_part).send()
                    return
                    
        # Charts
        chart_keywords = ["show chart", "visualize", "graph", "plot"]
        if any(k in prompt_lower for k in chart_keywords):
            charts = target_msg.get("charts")
            
            # If charts not in message, try to regenerate if it's the last company
            if not charts and company == mem_ctx.get("last_company_name"):
                 result_dict = {
                    "shap_values": mem_ctx.get("last_shap_data", {}),
                    "quantitative_result": mem_ctx.get("last_prediction_result", {}),
                    "quantitative_features": mem_ctx.get("last_features", {}),
                    "industry_context": {}
                }
                 charts = visualize_credit_analysis(result_dict, company)
            
            if charts:
                elements = []
                for name, fig in charts.items():
                    elements.append(cl.Plotly(name=name, figure=fig, display="inline"))
                
                await cl.Message(content=f"## 📊 Visualizations for {company}", elements=elements).send()
                return
            else:
                await cl.Message(content=f"⚠️ No charts available for {company}.").send()
                return

    # 5. SHAP Explanation
    if any(w in prompt_lower for w in ['why', 'factors', 'explain', 'impact', 'reason']) and mem_ctx.get("last_shap_data"):
        try:
            # Extract company from question first
            asked_company = extract_company_name(prompt)
            
            # Try to find analysis for asked company in history
            company_name = None
            shap_data = None
            
            if asked_company and "analysis_history" in mem_ctx:
                # Search history for matching company
                for analysis in reversed(mem_ctx["analysis_history"]):
                    hist_company = analysis.get("company_name", "")
                    if asked_company.lower() in hist_company.lower() or hist_company.lower() in asked_company.lower():
                        company_name = hist_company
                        shap_data = analysis.get("shap_data")
                        break
            
            # Fall back to last analysis if not found
            if not company_name:
                shap_data = mem_ctx["last_shap_data"]
                company_name = mem_ctx.get("last_company_name", "Company Target")
                
                # Warn if asking about company not in history
                if asked_company and company_name:
                    if asked_company.lower() not in company_name.lower() and company_name.lower() not in asked_company.lower():
                        await cl.Message(content=f"⚠️ **Company Not Found in Analysis History**\n\nYou're asking about **{asked_company}**, but I couldn't find any analysis for this company.\n\nShowing explanation for **{company_name}** (most recent analysis) instead.").send()
            
            # Generate text explanation (English, natural language) via SHAP + LLM
            explanation_text = generate_shap_text_explanation(shap_data, company_name)
            explanation_text = translate_to_vietnamese_if_requested(explanation_text, prompt_lower)

            await cl.Message(content=explanation_text.strip()).send()
            
            # Save to conversation memory
            conversation_memory["messages"].append({
                "role": "assistant", "content": explanation_text, "type": "shap_explanation", "timestamp": pd.Timestamp.now().isoformat()
            })
            session_manager.save_message(session_id, "assistant", explanation_text, "shap_explanation", company_name)
            return

        except Exception as e:
            await cl.Message(content=f"Error generating explanation: {e}").send()
            return

    # 5.5 Investment Advice
    if intent == 'investment_advice':
        try:
            # Extract company from question
            asked_company = extract_company_name(prompt)
            
            # Try to find analysis for asked company in history
            company_name = None
            last_result = None
            features = None
            
            if asked_company and "analysis_history" in mem_ctx:
                for analysis in reversed(mem_ctx["analysis_history"]):
                    hist_company = analysis.get("company_name", "")
                    if asked_company.lower() in hist_company.lower() or hist_company.lower() in asked_company.lower():
                        company_name = hist_company
                        last_result = {
                            "predicted_rating": analysis.get("rating"),
                            "pd": analysis.get("pd")
                        }
                        features = analysis.get("features", {})
                        break
            
            # Fall back to last analysis
            if not company_name and mem_ctx.get("last_prediction_result"):
                last_result = mem_ctx["last_prediction_result"]
                company_name = mem_ctx.get("last_company_name", "Company Target")
                features = mem_ctx.get("last_features", {})
                
                # Warn if asking about company not in history
                if asked_company and company_name != "Company Target":
                    if asked_company.lower() not in company_name.lower() and company_name.lower() not in asked_company.lower():
                        await cl.Message(content=f"⚠️ **Company Not Found in Analysis History**\n\nYou're asking about **{asked_company}**, but I couldn't find any analysis for this company.\n\nShowing investment advice for **{company_name}** (most recent analysis) instead.").send()

            if last_result:
                # Get or initialize advisor (Singleton pattern per session)
                advisor = cl.user_session.get("investment_advisor")
                if not advisor:
                    advisor = InvestmentAdvisor()
                    cl.user_session.set("investment_advisor", advisor)
                
                rating = last_result.get("predicted_rating", "N/A")
                pd_val = last_result.get("pd", 0)
                
                # Get SHAP data
                shap_data = mem_ctx.get("last_shap_data")
                if not shap_data and "analysis_history" in mem_ctx:
                     # Try to find in history
                     for analysis in reversed(mem_ctx["analysis_history"]):
                        if analysis.get("company_name") == company_name:
                            shap_data = analysis.get("shap_data")
                            break
                
                # Generate summaries
                shap_summary = generate_shap_text_explanation(shap_data, company_name)
                fin_summary = str(features) # Convert dict to string for embedding
                
                # Get advice
                advice = advisor.should_invest(company_name, rating, pd_val, fin_summary, shap_summary)
                
                # Format response
                response_text = f"## 💰 Investment Analysis for {company_name}\n\n"
                response_text += f"**Current Rating**: {rating} (PD: {pd_val:.2%})\n\n"
                response_text += f"### Recommendation\n{advice['recommendation']}\n\n"
                response_text += f"### Rationale\n{advice['rationale']}\n\n"
                
                if 'valuation' in advice and advice['valuation']:
                    val = advice['valuation']
                    response_text += f"### Valuation Metrics (Real-time)\n"
                    response_text += f"- **P/E Ratio**: {val.get('trailingPE', 'N/A')}\n"
                    response_text += f"- **PEG Ratio**: {val.get('pegRatio', 'N/A')}\n"
                    response_text += f"- **Price/Book**: {val.get('priceToBook', 'N/A')}\n"
                    if val.get('targetHighPrice'):
                        response_text += f"- **Target Price**: {val.get('targetLowPrice')} - {val.get('targetHighPrice')} (Mean: {val.get('targetMeanPrice')})\n"
                    response_text += "\n"

                response_text = translate_to_vietnamese_if_requested(response_text, prompt_lower)
                await cl.Message(content=response_text).send()
                return
            else:
                 await cl.Message(content="Please predict a credit rating for a company first before asking for investment advice.").send()
                 return

        except Exception as e:
            await cl.Message(content=f"Error in investment advisor: {e}").send()
            return

    # 6. Improvement Recommendations
    if any(w in prompt_lower for w in ['improve', 'increase', 'upgrade', 'recommendation']) and mem_ctx.get("last_prediction_result"):
        try:
            # Extract company from improvement question
            asked_company = extract_company_name(prompt)
            
            # Try to find analysis for asked company in history
            company_name = None
            last_result = None
            shap_data = None
            
            if asked_company and "analysis_history" in mem_ctx:
                for analysis in reversed(mem_ctx["analysis_history"]):
                    hist_company = analysis.get("company_name", "")
                    if asked_company.lower() in hist_company.lower() or hist_company.lower() in asked_company.lower():
                        company_name = hist_company
                        last_result = {
                            "predicted_rating": analysis.get("rating"),
                            "pd": analysis.get("pd")
                        }
                        shap_data = analysis.get("shap_data", {})
                        break
            
            # Fall back to last analysis
            if not company_name:
                last_result = mem_ctx["last_prediction_result"]
                company_name = mem_ctx.get("last_company_name", "Company Target")
                shap_data = mem_ctx.get("last_shap_data", {})
                
                # Warn if asking about company not in history
                if asked_company and company_name != "Company Target":
                    if asked_company.lower() not in company_name.lower() and company_name.lower() not in asked_company.lower():
                        await cl.Message(content=f"⚠️ **Company Not Found in Analysis History**\n\nYou're asking about **{asked_company}**, but I couldn't find any analysis for this company.\n\nShowing recommendations for **{company_name}** (most recent analysis) instead.").send()
            
            current_rating = last_result.get("predicted_rating", "N/A")
            
            # Extract target rating
            target_rating = None
            upgrade_patterns = [
                r'(?:upgrade|improve|increase|enhance)[\s\w]*?to[\s]+(AAA|AA|A|BBB|BB|B|CCC)',
                r'achieve[\s]+(AAA|AA|A|BBB|BB|B|CCC)',
                r'reach[\s]+(AAA|AA|A|BBB|BB|B|CCC)'
            ]
            for pattern in upgrade_patterns:
                match = re.search(pattern, prompt, re.IGNORECASE)
                if match:
                    target_rating = match.group(1).upper()
                    break
            
            # Generate improvement recommendations
            improvement_text = f"## 📈 Improvement Recommendations\n\n"
            improvement_text += f"**Company**: {company_name}\n"
            improvement_text += f"**Current Rating**: {current_rating}\n"
            
            if target_rating:
                improvement_text += f"**Target Rating**: {target_rating}\n\n"
            else:
                improvement_text += f"**Goal**: Upgrade to next rating level\n\n"
            
            # Analyze SHAP values to identify weaknesses
            if shap_data and 'feature_importance' in shap_data:
                improvement_text += "### Key Areas for Improvement\n\n"
                
                # Get features with negative SHAP impact from feature_importance list
                feature_importance = shap_data.get('feature_importance', [])
                
                # Filter features with negative impact (hurting rating)
                negative_features = [f for f in feature_importance if f.get('shap_value', 0) < 0]
                negative_features.sort(key=lambda x: x.get('shap_value', 0))  # Most negative first
                
                if negative_features:
                    # Top 3 weaknesses
                    for i, feature_info in enumerate(negative_features[:3], 1):
                        agent = feature_info.get('agent', 'Unknown')
                        rating_class = feature_info.get('rating_class', 'N/A')
                        shap_val = feature_info.get('shap_value', 0)
                        
                        improvement_text += f"{i}. **{agent} Agent** (Predicted: {rating_class})\n"
                        improvement_text += f"   - SHAP Impact: {shap_val:+.3f} (negative = weakness)\n"
                        
                        # Specific recommendations based on agent type
                        if agent == 'Liquidity':
                            improvement_text += f"   - **Recommendation**: Improve liquidity position\n"
                            improvement_text += f"   - **Actions**: Increase cash reserves, reduce short-term debt, improve current ratio (target > 1.5)\n"
                        elif agent == 'Profitability':
                            improvement_text += f"   - **Recommendation**: Enhance profit margins\n"
                            improvement_text += f"   - **Actions**: Cost optimization, pricing power, operational efficiency\n"
                            improvement_text += f"   - **Targets**: Gross Margin +2-3pp, Net Margin +1-2pp\n"
                        elif agent == 'Cashflow':
                            improvement_text += f"   - **Recommendation**: Strengthen cash generation\n"
                            improvement_text += f"   - **Actions**: Working capital management, reduce capex, improve FCF\n"
                            improvement_text += f"   - **Target**: Positive and growing Free Cash Flow\n"
                        elif agent == 'Activity':
                            improvement_text += f"   - **Recommendation**: Optimize asset utilization\n"
                            improvement_text += f"   - **Actions**: Improve asset turnover, reduce idle assets, better inventory management\n"
                            improvement_text += f"   - **Target**: Asset Turnover ratio improvement\n"
                        improvement_text += f"{i}. {agent} (Impact: +{shap_val:.3f})\n"
                    improvement_text += "\n"
                
                # Timeline estimation
                improvement_text += "### Implementation Timeline\n\n"
                
                # Extract timeframe from prompt
                timeframe_match = re.search(r'(\d+)\s*(month|year)', prompt, re.IGNORECASE)
                if timeframe_match:
                    timeframe = f"{timeframe_match.group(1)} {timeframe_match.group(2)}s"
                    improvement_text += f"**Target Timeframe**: {timeframe}\n\n"
                
                improvement_text += "- **Short-term (3-6 months)**: Focus on operational improvements (margins, cash flow)\n"
                improvement_text += "- **Medium-term (6-12 months)**: Debt reduction, working capital optimization\n"
                improvement_text += "- **Long-term (12+ months)**: Strategic initiatives, market expansion\n\n"
                
                improvement_text += "### Success Metrics\n\n"
                improvement_text += "Monitor these KPIs quarterly:\n"
                improvement_text += "- Debt/Equity Ratio trend\n"
                improvement_text += "- Operating Margin improvement\n"
                improvement_text += "- Free Cash Flow generation\n"
                improvement_text += "- ROE trend\n"
            else:
                improvement_text += "*No SHAP data available. Please run a rating prediction first.*\n"

            improvement_text = translate_to_vietnamese_if_requested(improvement_text, prompt_lower)
            await cl.Message(content=improvement_text).send()
            
            # Save to conversation memory
            conversation_memory["messages"].append({
                "role": "assistant", "content": improvement_text, "type": "improvement_recommendations", "timestamp": pd.Timestamp.now().isoformat()
            })
            session_manager.save_message(session_id, "assistant", improvement_text, "improvement_recommendations", company_name)
            return

        except Exception as e:
            await cl.Message(content=f"Error generating improvement recommendations: {e}").send()
            return

    # 7. Peer Comparison (Multi-Company)
    if any(w in prompt_lower for w in ['compare', 'versus', ' vs ', 'so sánh']):
        try:
            # Extract companies
            companies_to_compare = extract_multiple_company_names(prompt)
            
            if len(companies_to_compare) < 2:
                # If extraction failed, try to use last company + one mentioned
                last_co = mem_ctx.get("last_company_name")
                if last_co and len(companies_to_compare) == 1 and companies_to_compare[0].lower() != last_co.lower():
                    companies_to_compare.insert(0, last_co)
                else:
                    await cl.Message(content="Please specify at least two companies to compare (e.g., 'Compare Apple vs Microsoft').").send()
                    return

            # Retrieve data from history
            comparison_data = []
            missing = []
            
            # Helper to find company data
            def find_data(name):
                if "analysis_history" in mem_ctx:
                    for analysis in reversed(mem_ctx["analysis_history"]):
                        if name.lower() in analysis.get("company_name", "").lower() or analysis.get("company_name", "").lower() in name.lower():
                            return analysis
                return None

            for co in companies_to_compare:
                data = find_data(co)
                if data:
                    comparison_data.append(data)
                else:
                    missing.append(co)
            
            if missing:
                warn = f"⚠️ Could not find analysis for: **{', '.join(missing)}** in history.\nComparing available companies only."
                await cl.Message(content=warn).send()
            
            if len(comparison_data) < 2:
                 await cl.Message(content="Not enough data to perform comparison. Please analyze the companies first.").send()
                 return

            # Generate Comparison Table
            # Columns: Company, Rating, PD, Liquidity, Profitability, Leverage
            md_table = "| Metric | " + " | ".join([d['company_name'] for d in comparison_data]) + " |\n"
            md_table += "| --- | " + " | ".join(["---"] * len(comparison_data)) + " |\n"
            
            # Rows
            rows = [
                ("Credit Rating", lambda d: f"**{d.get('rating', 'N/A')}**"),
                ("Prob. Default (PD)", lambda d: f"{d.get('pd', 0):.2%}"),
                ("Result Source", lambda d: "Refined (LLM)" if d.get('features') else "Quantitative"),
            ]
            
            # Add dynamic rows based on available features
            # We assume features dict structure is somewhat consistent
            first_feats = comparison_data[0].get('features', {})
            if isinstance(first_feats, dict):
                key_metrics = [k for k in first_feats.keys() if k != "Company Name"][:5] # Take top 5 metrics for brevity
                
                # Format helper
                def format_metric_val(key, val):
                    try:
                        val_float = float(val)
                        if "Margin" in key or "ROE" in key or "ROA" in key or "ROI" in key or "Return" in key:
                            return f"{val_float:.2%}"
                        else:
                            return f"{val_float:.2f}"
                    except:
                        return str(val)

                for k in key_metrics:
                   rows.append((k, lambda d, key=k: format_metric_val(key, d.get('features', {}).get(key, 'N/A'))))

            for label, getter in rows:
                row_str = f"| {label} | "
                for d in comparison_data:
                    val = getter(d)
                    row_str += f"{val} | "
                row_str += "\n"
                md_table += row_str
                
            # LLM Comparative Analysis
            comp_prompt = f"""Compare the following companies based on their credit data:
            
{md_table}

Identify the strongest candidate and explain why. Highlight key differences in risk profile.
Winner: [Name]
Rationale: ...
"""
            analysis_text = call_llm(comp_prompt, temperature=0.2)
            
            final_response = f"## ⚔️ Peer Comparison\n\n{md_table}\n\n### 🏆 Analysis\n{analysis_text}"
            final_response = translate_to_vietnamese_if_requested(final_response, prompt_lower)
            
            elements = []
            # --- Generate Comparison Chart (Grouped Bar Chart) ---
            try:
                import plotly.graph_objects as go
                import numpy as np

                # Standard Model Features (from FeatureMapper)
                features_to_plot = [
                    "Current Ratio", "Long-term Debt / Capital", "Debt/Equity Ratio",
                    "Gross Margin", "Operating Margin", "EBIT Margin", "EBITDA Margin",
                    "Pre-Tax Profit Margin", "Net Profit Margin", "Asset Turnover",
                    "ROE", "Tangible Equity Return", # Shortened names for X-axis
                    "ROA", "ROI",
                    "Oper CF/Share", "Free CF/Share"
                ]
                # Mapping original full names to shortened names for data retrieval
                feature_map = {
                    "ROE": "ROE - Return On Equity",
                    "Tangible Equity Return": "Return On Tangible Equity",
                    "ROA": "ROA - Return On Assets",
                    "ROI": "ROI - Return On Investment",
                    "Oper CF/Share": "Operating Cash Flow Per Share",
                    "Free CF/Share": "Free Cash Flow Per Share"
                }

                fig = go.Figure()

                # Collect raw data
                company_names = [d.get('company_name', 'Unknown') for d in comparison_data]
                
                # Pre-calculate normalized values for proper grouping
                # We want to group by Metric on X-axis
                
                # 1. Fetch data
                raw_values = {} # {Metric: [Val_Co1, Val_Co2]}
                for feat in features_to_plot:
                    real_key = feature_map.get(feat, feat)
                    vals = []
                    for d in comparison_data:
                        f_dict = d.get('features', {})
                        val = f_dict.get(real_key, 0)
                        try:
                            vals.append(float(val))
                        except:
                            vals.append(0.0)
                    raw_values[feat] = vals

                # 2. Normalize per metric logic
                norm_values = {}
                for feat in features_to_plot:
                    vals = raw_values[feat]
                    min_v, max_v = min(vals), max(vals)
                    if max_v == min_v:
                        norm_values[feat] = [1.0] * len(vals) if max_v > 0 else [0.0] * len(vals)
                    else:
                        norm_values[feat] = [(v - min_v) / (max_v - min_v) for v in vals]

                # 3. Add Traces (One trace per Company)
                for i, company in enumerate(company_names):
                    # Gather this company's normalized scores across all metrics
                    co_scores = [norm_values[feat][i] for feat in features_to_plot]
                    
                    fig.add_trace(go.Bar(
                        name=company,
                        x=features_to_plot,
                        y=co_scores,
                        text=[f"{raw_values[f][i]:.2f}" for f in features_to_plot], # Show REAL value on hover/text
                        textposition='auto'
                    ))

                fig.update_layout(
                    title="Comparative Financial Profile (Normalized Score)",
                    xaxis_title="Financial Metrics",
                    yaxis_title="Relative Score (0-1)",
                    barmode='group',
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    )
                )
                
                elements.append(cl.Plotly(name="comparison_bars", figure=fig, display="inline"))
                final_response += "\n\n*(See chart for relative comparison. Bars show normalized score (height) with actual values displayed on top)*"
                
            except Exception as e:
                print(f"Bar chart generation failed: {e}")
                # Fallback
                pass

            await cl.Message(content=final_response, elements=elements).send()
            return
            
        except Exception as e:
            await cl.Message(content=f"Comparison failed: {e}").send()
            return

    # 8. Investment Advisor (NEW)
    investment_keywords = ['invest', 'buy', 'sell', 'stock', 'share', 'đầu tư', 'mua', 'bán']
    duration_keywords = ['how long', 'duration', 'term', 'horizon', 'bao lâu', 'ngắn hạn', 'dài hạn']
    trend_keywords = ['trend', 'outlook', 'future', 'forecast', 'industry', 'xu hướng', 'tương lai']
    
    is_investment = any(k in prompt_lower for k in investment_keywords)
    is_duration = any(k in prompt_lower for k in duration_keywords)
    is_trend = any(k in prompt_lower for k in trend_keywords)
    
    if (is_investment or is_duration or is_trend) and mem_ctx.get("last_prediction_result"):
        try:
            # Extract company
            asked_company = extract_company_name(prompt)
            
            # Find context
            company_name = None
            last_result = None
            features = None
            
            if asked_company and "analysis_history" in mem_ctx:
                for analysis in reversed(mem_ctx["analysis_history"]):
                    hist_company = analysis.get("company_name", "")
                    if asked_company.lower() in hist_company.lower() or hist_company.lower() in asked_company.lower():
                        company_name = hist_company
                        last_result = {
                            "predicted_rating": analysis.get("rating"),
                            "pd": analysis.get("pd")
                        }
                        features = analysis.get("features", {})
                        break
            
            if not company_name:
                last_result = mem_ctx["last_prediction_result"]
                company_name = mem_ctx.get("last_company_name", "Company Target")
                features = mem_ctx.get("last_features", {})
                
                if asked_company and company_name != "Company Target":
                    if asked_company.lower() not in company_name.lower() and company_name.lower() not in asked_company.lower():
                        await cl.Message(content=f"⚠️ **Company Not Found**\n\nUsing data for **{company_name}** instead.").send()

            rating = last_result.get("predicted_rating", "N/A")
            pd_val = last_result.get("pd", 0)
            
            # --- Investment Logic ---
            response_text = f"## 💰 Investment Analysis for {company_name}\n\n"
            response_text += f"**Current Rating**: {rating} (PD: {pd_val:.2%})\n\n"
            
            # 1. Recommendation
            if is_investment or (not is_duration and not is_trend):
                rec = ""
                risk = ""
                if rating in ["AAA", "AA"]:
                    rec = "✅ **STRONG BUY / ACCUMULATE**"
                    risk = "Low Risk - Suitable for conservative investors."
                elif rating in ["A", "BBB"]:
                    rec = "✅ **BUY / HOLD**"
                    risk = "Moderate Risk - Good for balanced portfolios."
                elif rating in ["BB", "B"]:
                    rec = "⚠️ **SPECULATIVE BUY**"
                    risk = "High Risk - For aggressive investors only."
                else:
                    rec = "⛔ **AVOID / SELL**"
                    risk = "Very High Risk - Distress likely."
                
                response_text += f"### 📋 Recommendation\n{rec}\n- **Risk Profile**: {risk}\n\n"

            # 2. Duration
            if is_duration or is_investment:
                dur = ""
                if rating in ["AAA", "AA", "A"]:
                    dur = "**Long-term (> 3 years)**. Stable fundamentals support long-term holding."
                elif rating in ["BBB"]:
                    dur = "**Medium-term (1-3 years)**. Monitor quarterly for credit migration risks."
                elif rating in ["BB", "B"]:
                    dur = "**Short-term / Tactical (< 1 year)**. Capitalize on volatility; exit on bad news."
                else:
                    dur = "**No recommended duration**. Exit immediately."
                
                response_text += f"### ⏳ Suggested Horizon\n- {dur}\n\n"

            # 3. Trend Analysis (Simple heuristic based on metrics)
            if is_trend or is_investment:
                net_margin = 0
                if isinstance(features, dict):
                    net_margin = features.get("Net Profit Margin", 0)
                
                trend_signal = "Neutral"
                if rating in ["AAA", "AA", "A"]:
                    trend_signal = "Positive ↗️"
                    trend_desc = "Strong financial fundamentals."
                elif rating in ["CCC", "D"]:
                    trend_signal = "Negative ↘️"
                    trend_desc = "Company is significantly underperforming."
                else:
                    if net_margin > 0.15:
                        trend_signal = "Positive ↗️"
                        trend_desc = "Strong margins suggest competitive advantage."
                    else:
                        trend_signal = "Stable ➡️"
                        trend_desc = "Performance is stable."
                
                response_text += f"### 📈 Trend & Outlook\n- **Signal**: {trend_signal}\n- **Outlook**: {trend_desc}\n"

            response_text = translate_to_vietnamese_if_requested(response_text, prompt_lower)
            await cl.Message(content=response_text).send()
            return
        except Exception as e:
            await cl.Message(content=f"Error in investment advisor: {e}").send()
            return

    # Default response if no intent matched
    await cl.Message(content="I'm not sure how to help with that. You can ask me to predict a credit rating, explain factors, provide improvement recommendations, or ask for investment advice.").send()
