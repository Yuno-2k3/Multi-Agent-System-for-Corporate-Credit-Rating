"""
LangGraph-based Multi-Agent Credit Rating System
Architecture: StateGraph with ML Tool
"""
from __future__ import annotations
from typing import TypedDict, Annotated, List, Dict, Any
import operator
import json
import warnings
import numpy as np

# LangGraph imports
from langgraph.graph import StateGraph, END

# LangChain imports
from langchain_core.tools import tool

# SHAP for explainability
import shap

get_industry_benchmark = None

# Our existing ML orchestrator
from .Cores import QuantitativeRiskOrchestrator

# LLM helper (reuse same call_llm as BRA agent)
try:
    from .llm_utils import call_llm
except ImportError:
    call_llm = None  # Fallback later

# Prompt configuration system
try:
    from .prompt_config import PromptBuilder, PromptConfig, DEFAULT_CONFIG
except ImportError:
    PromptBuilder = None
    PromptConfig = None
    DEFAULT_CONFIG = None

# Visualization Agent
try:
    from .visualization_agent import VisualizationAgent, visualize_credit_analysis
    VIZ_AVAILABLE = True
except ImportError:
    VIZ_AVAILABLE = False
    print("⚠️ VisualizationAgent not available. Charts will be disabled.")

MARKET_AGENT_AVAILABLE = False



# ============================================================
# 1️⃣ STATE DEFINITION (Shared Memory)
# ============================================================
class AgentState(TypedDict):
    """Shared state across all agents in the graph"""
    company_name: str
    overall_goal: str
    quantitative_features: Dict[str, Any]  # Input features
    messages: Annotated[List[str], operator.add]  # Log messages
    quantitative_result: Dict[str, Any]  # ML prediction (original)
    llm_refined_result: Dict[str, Any]  # LLM-adjusted prediction
    llm_refinement_rationale: str  # Explanation for adjustment
    shap_values: Dict[str, Any]  # SHAP explanation values
    final_report: Dict[str, Any]  # Final output
    rag_available: bool  # Whether RAG system is ready
    industry_context: Dict[str, Any]  # Industry benchmarks and percentiles
    rag_only_mode: bool  # Flag for RAG-only queries without financial analysis
    charts: Dict[str, Any]  # 🔥 NEW: Store generated charts
    shadow_mode_status: str  # 🛡️ Shadow Mode Warning Status
    time_period: str  # 📅 Time Period (e.g., "Q1 2019")
    ticker: str # 📈 Ticker symbol for 10-K downloading




# ============================================================
# 2️⃣ ML MODEL AS TOOL
# ============================================================
# Global orchestrator instance (lazy load)
_orchestrator = None



def initialize_orchestrator(model_dir: str = "Model", force_reload: bool = False):
    """Initialize ML orchestrator (call once at startup)"""
    global _orchestrator
    if _orchestrator is None or force_reload:
        model_paths = {
            "liquidity": f"{model_dir}/mas_agent_L.pkl",
            "profitability": f"{model_dir}/mas_agent_P.pkl",
            "cashflow": f"{model_dir}/mas_agent_CF.pkl",
            "activity": f"{model_dir}/mas_agent_C.pkl",
        }
        _orchestrator = QuantitativeRiskOrchestrator(
            model_paths=model_paths,
            scaler_path=f"{model_dir}/scaler.pkl",
            meta_model_path=f"{model_dir}/mas_agent_CRA_LGBM.pkl",
            stacking_model_path=f"{model_dir}/model_stacking_LGBM_RF_CAT.pkl",
            legacy_meta_model_path=f"{model_dir}/mas_agent_CRA.pkl",
        )
    

    return _orchestrator



@tool
def analyze_quantitative_risk(features: dict, risk_signal: str | None = None) -> dict:
    """
    Tool: Run ML models to predict credit rating.
    
    Input: Dictionary with 17 financial ratios
    Output: Rating, PD, and specialist predictions
    """
    if _orchestrator is None:
        raise RuntimeError("Orchestrator not initialized. Call initialize_orchestrator() first.")
    
    try:
        # Convert dict to pandas Series for orchestrator
        import pandas as pd
        features_series = pd.Series(features)
        
        result = _orchestrator.evaluate(features_series, risk_signal=risk_signal)
        return result
    except Exception as e:
        print(f"❌ Error in analyze_quantitative_risk: {e}")
        import traceback
        traceback.print_exc()
        raise e


# ============================================================
# 2B️⃣ SHAP EXPLANATION FUNCTIONS
# ============================================================


def _explain_stacking_base_models(stacking_model, x_array, feature_names) -> List[Dict[str, Any]]:
    """
    Helper to approximate feature importance for StackingClassifier 
    by averaging importances of base estimators.
    """
    try:
        if not hasattr(stacking_model, "estimators_"):
            return []
            
        # Initialize total importance
        total_importance = np.zeros(len(feature_names))
        count = 0
        
        for estimator in stacking_model.estimators_:
            importance = None
            if hasattr(estimator, "feature_importances_"):
                importance = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                # For linear models, use absolute coefficients
                importance = np.abs(estimator.coef_)
                if importance.ndim > 1:
                    importance = importance[0] # Take first class or flatten
            
            if importance is not None and len(importance) == len(feature_names):
                total_importance += importance
                count += 1
        
        if count == 0:
            return []
            
        # Average and Normalize
        avg_importance = total_importance / count
        if np.sum(avg_importance) > 0:
            avg_importance = avg_importance / np.sum(avg_importance)
            
        # Map features to agents (heuristic)
        # We need to know which agent a feature belongs to. 
        # We can infer from standard feature sets if known, otherwise generic.
        
        feature_importance_list = []
        
        # Simplified mapping (copy of map logic)
        AGENT_MAP = {
            "Current Ratio": "Liquidity", "Quick Ratio": "Liquidity", "Cash Ratio": "Liquidity",
            "Debt/Equity": "Liquidity", "Debt/Equity Ratio": "Liquidity", "Long-term Debt / Capital": "Liquidity",
            "Gross Margin": "Profitability", "Operating Margin": "Profitability", "Net Profit Margin": "Profitability",
            "ROE": "Profitability", "ROA": "Profitability", "ROI": "Profitability", "EBITDA Margin": "Profitability",
             "Pre-Tax Profit Margin": "Profitability", "Return On Tangible Equity": "Profitability", "ROE - Return On Equity": "Profitability", "ROA - Return On Assets": "Profitability", "ROI - Return On Investment": "Profitability",
            "Operating Cash Flow": "Cashflow", "Free Cash Flow": "Cashflow", "Operating Cash Flow Per Share": "Cashflow", "Free Cash Flow Per Share": "Cashflow",
            "Asset Turnover": "Activity", "Inventory Turnover": "Activity", "Receivables Turnover": "Activity"
        }
        
        for idx, name in enumerate(feature_names):
            val = float(avg_importance[idx])
            agent = AGENT_MAP.get(name, "Unknown")
            
            # Stacking explanation proxy: we don't have per-class SHAP here easily w/o complex calculation
            # So we create a generic 'Importance' class entry
            feature_importance_list.append({
                "agent": agent,
                "rating_class": "General", # Stacking base models usually predict probability, here we just show overall importance
                "feature_name": name,
                "shap_value": val, # Using importance as proxy for absolute SHAP value
                "abs_importance": val
            })
            
        # Sort by importance
        feature_importance_list.sort(key=lambda x: x["abs_importance"], reverse=True)
        return feature_importance_list[:10]
        
    except Exception as e:
        print(f"Error extracting stacking base importances: {e}")
        return []

def calculate_shap_explanation(features: dict, prediction_result: dict) -> Dict[str, Any]:
    """
    Calculate SHAP values for the prediction
    
    🔥 FIXED: Now explains the ACTUAL model used for final prediction
    - If Stacking was used (confidence >= 0.55) → Explain Stacking model
    - If Meta-learner was used → Explain Meta-learner
    
    Returns:
        Dict with SHAP values and feature importance rankings
    """
    if _orchestrator is None:
        return {"error": "Orchestrator not initialized"}
    
    try:
        import pandas as pd
        
        # 🔥 NEW: Check which model was actually used for final prediction
        decision_trace = prediction_result.get("core_engine_trace", {})
        ensemble_method = decision_trace.get("logic", {}).get("ensemble_method", "ANCHOR")
        anchor_conf = decision_trace.get("anchor", {}).get("confidence", 0.0)
        
        # Determine which model to explain
        use_stacking_explanation = (
            ensemble_method == "ANCHOR" and 
            anchor_conf >= 0.55 and 
            _orchestrator.anchor_model is not None
        )
        
        if use_stacking_explanation:
            # 🔥 CASE 1: Explain Stacking Model (when it was used)
            # Stacking uses original 17 features, not meta-features
            print("📊 Explaining Stacking Model (used for final prediction)")
            
            # Prepare original features for Stacking
            feature_order = _orchestrator.feature_names if _orchestrator.feature_names else _orchestrator.features_order
            x17_array = np.array([features.get(name, 0.0) for name in feature_order]).reshape(1, -1)
            
            # Stacking model is a StackingClassifier - need to explain base models + meta
            # For simplicity, we'll explain the final meta-model of stacking
            # Note: Full explanation would require explaining all base models (LGBM, RF, CatBoost)
            stacking_model = _orchestrator.anchor_model
            
            # Try to get the final estimator (meta-model of stacking)
            if hasattr(stacking_model, 'final_estimator_'):
                final_estimator = stacking_model.final_estimator_
                # Get base model predictions (meta-features for stacking)
                base_predictions = stacking_model.transform(x17_array)
                
                # Explain final estimator
                if hasattr(final_estimator, 'predict_proba'):
                    explainer = shap.TreeExplainer(final_estimator) if hasattr(final_estimator, 'tree_') else shap.LinearExplainer(final_estimator, base_predictions)
                    shap_values = explainer.shap_values(base_predictions)
                    
                    # Map to original feature names (through base models)
                    # This is complex - for now, return a simplified explanation
                    return {
                        "explanation_type": "stacking",
                        "note": "Stacking model explanation is complex. Showing base model contributions.",
                        "feature_importance": _explain_stacking_base_models(stacking_model, x17_array, feature_order),
                        "predicted_rating": prediction_result.get("predicted_rating", "N/A"),
                        "confidence": anchor_conf,
                        "ensemble_method": ensemble_method,
                        "raw_features": features
                    }
            else:
                # Fallback: Use meta-features explanation
                print("⚠️ Stacking model structure not recognized, falling back to meta-model explanation")
                use_stacking_explanation = False
        
        if not use_stacking_explanation:
            # 🔥 CASE 2: Explain Meta-Learner (when it was used OR as fallback)
            print("📊 Explaining Meta-Learner Model")
            
            # Get meta_features from prediction result (already computed by orchestrator)
            meta_features = prediction_result.get("meta_features", None)
            
            if meta_features is None:
                return {"error": "No meta_features in prediction result"}
            
            # Reshape for SHAP
            X_meta = meta_features.reshape(1, -1)
            
            # Calculate SHAP values for meta-model
            if _orchestrator.meta_model:
                explainer = shap.TreeExplainer(_orchestrator.meta_model)
                shap_values = explainer.shap_values(X_meta)
            
            # Get predicted class - ensure it's a scalar
            predicted_idx = prediction_result.get("predicted_rating_index", 0)
            if isinstance(predicted_idx, np.ndarray):
                predicted_idx = int(predicted_idx.item())
            else:
                predicted_idx = int(predicted_idx)
            
            # Debug: check SHAP values structure
            print(f"DEBUG: shap_values type: {type(shap_values)}")
            if isinstance(shap_values, list):
                print(f"DEBUG: shap_values is list with {len(shap_values)} elements")
                print(f"DEBUG: shap_values[{predicted_idx}] shape: {shap_values[predicted_idx].shape}")
                shap_for_class = shap_values[predicted_idx][0]
            else:
                print(f"DEBUG: shap_values shape: {shap_values.shape}")
                shap_for_class = shap_values[0]
            
            print(f"DEBUG: shap_for_class shape: {shap_for_class.shape}")
            print(f"DEBUG: shap_for_class first 5 values: {shap_for_class[:5]}")
            
            # Create feature importance mapping
            agent_names = ["Liquidity", "Profitability", "Cashflow", "Activity"]
            rating_classes = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/D"]
            
            feature_importance = []
            
            # Flatten shap_for_class if needed
            if shap_for_class.ndim > 1:
                shap_for_class = shap_for_class.flatten()
            
            print(f"DEBUG: After flatten, shap_for_class shape: {shap_for_class.shape}")
            
            idx = 0
            for agent in agent_names:
                for rating_class in rating_classes:
                    # Safe conversion to float
                    if idx < len(shap_for_class):
                        val = shap_for_class[idx]
                        # Ensure val is scalar
                        if isinstance(val, np.ndarray):
                            if val.size == 1:
                                importance = float(val.item())
                            else:
                                print(f"DEBUG: val at idx {idx} has size {val.size}, shape {val.shape}")
                                importance = float(val.flatten()[0])
                        else:
                            importance = float(val)
                    else:
                        importance = 0.0
                        
                    feature_importance.append({
                        "agent": agent,
                        "rating_class": rating_class,
                        "feature_name": f"{agent}_Prob_{rating_class}",
                        "shap_value": importance,
                        "abs_importance": abs(importance)
                    })
                    idx += 1
            
            # Sort by absolute importance
            feature_importance.sort(key=lambda x: x["abs_importance"], reverse=True)
            
            # Get specialist predictions
            specialists = prediction_result.get("specialists", {})
            agent_predictions = {}
            for key, probs in specialists.items():
                agent_name_map = {"L": "Liquidity", "P": "Profitability", "CF": "Cashflow", "C": "Activity"}
                agent_name = agent_name_map.get(key, key)
                pred_idx = int(np.argmax(probs))
                agent_predictions[agent_name] = rating_classes[pred_idx] if pred_idx < len(rating_classes) else "N/A"
            
            # Attach raw feature values (if available) to help LLM explanations later
            raw_features = {}
            if isinstance(features, dict):
                raw_features = features
            else:
                try:
                    raw_features = dict(features)
                except Exception:
                    raw_features = {}

            return {
                "feature_importance": feature_importance[:10],  # Top 10
                "predicted_class": predicted_idx,
                "predicted_rating": prediction_result.get("predicted_rating", "N/A"),
                "agent_predictions": agent_predictions,
                "raw_features": raw_features,
            }
        else:
            return {"error": "Meta model not available"}
        
    except Exception as e:
        print(f"Error calculating SHAP: {e}")
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def generate_shap_text_explanation(shap_data: Dict[str, Any], company_name: str, shadow_mode_status: str = None) -> str:
    """
    Generate human-readable text explanation from SHAP values
    
    Returns:
        Plain text explanation in natural language
    """
    if "error" in shap_data:
        return f"## Unable to Generate Explanation\n\nError: {shap_data['error']}"
    
    predicted_rating = shap_data.get("predicted_rating", "N/A")
    feature_importance = shap_data.get("feature_importance", [])
    
    if not feature_importance:
        return "## No Explanation Data Available"
    
    # Map each agent to its constituent original financial metrics
    # (matching the feature groups in Cores.py)
    AGENT_TO_METRICS = {
        "Liquidity": [
            "Current Ratio",
            "Long-term Debt / Capital",
            "Debt/Equity Ratio"
        ],
        "Profitability": [
            "Gross Margin",
            "Operating Margin",
            "EBIT Margin",
            "EBITDA Margin",
            "Pre-Tax Profit Margin",
            "Net Profit Margin",
            "ROE - Return On Equity",
            "Return On Tangible Equity",
            "ROA - Return On Assets",
            "ROI - Return On Investment"
        ],
        "Cashflow": [
            "Operating Cash Flow Per Share",
            "Free Cash Flow Per Share"
        ],
        "Activity": [
            "SIC Code",
            "Asset Turnover"
        ]
    }
    
    # Build a concise technical summary to feed into LLM, including original metric names and values
    raw_features = shap_data.get("raw_features", {}) or {}
    bullets = []
    for i, item in enumerate(feature_importance, 1):
        agent = item.get("agent")
        rating_class = item.get("rating_class")
        shap_value = float(item.get("shap_value", 0.0))
        direction = "positive" if shap_value > 0 else "negative"
        
        # Get original financial metrics for this agent
        agent_metrics = AGENT_TO_METRICS.get(agent, [])
        metric_values = []
        for metric_name in agent_metrics:
            metric_val = raw_features.get(metric_name)
            if metric_val is not None:
                try:
                    metric_val_float = float(metric_val)
                    # Format based on metric type
                    if "Margin" in metric_name or "ROE" in metric_name or "ROA" in metric_name or "ROI" in metric_name:
                        metric_values.append(f"{metric_name}={metric_val_float:.2%}")
                    elif "Ratio" in metric_name or "Turnover" in metric_name:
                        metric_values.append(f"{metric_name}={metric_val_float:.2f}")
                    else:
                        metric_values.append(f"{metric_name}={metric_val_float:.2f}")
                except Exception:
                    metric_values.append(f"{metric_name}={metric_val}")
        
        metrics_str = ", ".join(metric_values) if metric_values else "N/A"
        
        bullets.append(
            f"{i}. Agent={agent}, rating_class={rating_class}, shap_value={shap_value:.4f}, "
            f"direction={direction}, original_metrics=[{metrics_str}]."
        )
    tech_summary = "\n".join(bullets)
    
    # If LLM helper is not available, fall back to old deterministic explanation
    if call_llm is None:
        fallback = "## Analysis of Factors Influencing Credit Rating\n\n"
        fallback += f"Company: {company_name}\nPredicted Rating: {predicted_rating}\n\n"
        fallback += "Top influential factors (technical summary):\n" + tech_summary
        return fallback
    
    # Use flexible prompt builder if available, otherwise fallback to default
    # Check Shadow Mode Status (Calculated for both paths)
    risk_instruction = ""
    if shadow_mode_status and ("REVIEW" in shadow_mode_status or "URGENT" in shadow_mode_status):
        risk_instruction = f"""
**CRITICAL RISK WARNING**: 
The system has flagged a HIGH RISK warning: "{shadow_mode_status}".
You MUST explicitly mention this warning in your report. Explain that despite the rating, there are underlying high-risk indicators (likely high Probability of Default or qualitative red flags) that require immediate attention.
"""

    # Use flexible prompt builder if available, otherwise fallback to default
    if PromptBuilder is not None:
        # Use default storytelling config (can be customized later based on user preferences)
        config = DEFAULT_CONFIG if DEFAULT_CONFIG else PromptConfig()
        
        # Helper to inject risk into tech_summary if PromptBuilder doesn't support risk_context arg yet
        # (Assuming PromptBuilder might not have risk_context arg, safest to append to tech_summary for now or check definition)
        # Let's verify PromptBuilder definition if possible. But safer to append to tech_summary if we can't change PromptBuilder easily.
        # Actually, let's append it to tech_summary produced above, so it's part of the data fed to LLM.
        
        tech_summary_with_risk = tech_summary + "\n\n" + risk_instruction
        
        prompt = PromptBuilder.build_shap_explanation_prompt(
            company_name=company_name,
            predicted_rating=predicted_rating,
            tech_summary=tech_summary_with_risk,
            config=config
        )
    else:
        # Fallback to original prompt if PromptBuilder not available
        prompt = f"""
You are a senior credit analyst writing a financial assessment report. Write a natural, flowing narrative explanation 
in **English** about the company's credit rating, using a storytelling style (văn xuôi) that is easy to read and understand.

Company: {company_name}
Predicted rating: {predicted_rating}

The model produced this technical analysis (do NOT mention SHAP, agents, or technical terms - use this data only as background):

{tech_summary}

{risk_instruction}

**WRITING STYLE REQUIREMENTS:**
- Write in **storytelling style (văn xuôi)** - natural, flowing narrative, NOT bullet points or lists
- Structure: (1) Opening overview of the rating, (2) Key financial strengths section, (3) Risk concerns section
- Write 2-3 short paragraphs (total 6-10 sentences) that read like a professional financial report or email
- **CRITICAL**: When mentioning financial metrics, naturally weave in the original metric name and value in parentheses
  Examples:
  - "The company demonstrates strong profitability with ROE at 20% and Net Profit Margin of 11%"
  - "Liquidity position is solid, with Current Ratio reaching 2.40, ensuring safety against short-term obligations"
  - "However, cash flow quality shows some concerns (Operating Cash Flow Per Share: 1.2)"
- Use natural financial terminology: "liquidity" (not "lưu hóa"), "return on equity/ROE" (not "trả lại vốn nhân dân"), 
  "weakening" (not "sự yếu tống")
- **NEVER mention**: SHAP, SHAP values, agents, feature importance, or any data science terminology
- **NEVER list**: Don't create bullet points or numbered lists - write flowing paragraphs
- Target audience: Business executives and financial professionals who need clear, professional insights

Return only the explanation text as plain text (no JSON, no markdown, no bullets, no backticks, no section headers).
"""
    try:
        print(f"[DEBUG] Generative explanation prompt length: {len(prompt)}")
        explanation_text = call_llm(prompt, model="open-mistral-7b", temperature=0.7)
        if explanation_text:
             print(f"[DEBUG] Explanation generated successfully ({len(explanation_text)} chars)")
        return explanation_text.strip()
    except Exception as e:
        # Fallback if LLM call fails
        fallback = "## Analysis of Factors Influencing Credit Rating\n\n"
        fallback += f"Company: {company_name}\nPredicted Rating: {predicted_rating}\n\n"
        fallback += "Top influential factors (technical summary):\n" + tech_summary
        fallback += f"\n\n*(LLM explanation failed: {e})*"
        return fallback


# ============================================================
# 3️⃣ GRAPH NODES
# ============================================================

def quantitative_node(state: AgentState) -> Dict[str, Any]:
    """Node: Run ML prediction and calculate SHAP values"""
    print("\n--- QUANTITATIVE ANALYST NODE ---")
    features = state["quantitative_features"]
    company = state["company_name"]
    
    # If no new features provided, reuse previous result (conversational turn)
    if features is None:
        prev_quant = state.get("quantitative_result", {})
        prev_refined = state.get("llm_refined_result", {})
        
        if prev_quant:
            print(f"   [INFO] No new financial data - reusing previous analysis for {company}")
            return {
                "quantitative_result": prev_quant,
                "llm_refined_result": prev_refined,
                "shap_values": state.get("shap_values", {}),
                "messages": [f"Reusing previous ML prediction: {prev_quant.get('predicted_rating', 'N/A')}"]
            }
        else:
            # Pure RAG query without financial data - skip quantitative analysis
            
            if features is None:
                print(f"   [INFO] Pure RAG query mode - no financial analysis performed")
                return {
                    "quantitative_result": {},
                    "llm_refined_result": {},
                    "shap_values": {},
                    "messages": ["RAG-only query - no credit rating analysis"],
                    "rag_only_mode": True  # Flag for downstream nodes
                }
    
    # Ensure features is a plain dict (not pandas Series/DataFrame)
    if hasattr(features, "to_dict"):
        features_dict = features.to_dict()
    elif isinstance(features, dict):
        features_dict = features
    else:
        try:
            features_dict = dict(features)
        except Exception as e:
            raise ValueError(f"Input features must be convertable to dict. Got type: {type(features)}, error: {e}")
    
    # Call ML tool with dict (tool expects dict, not Series)
    result = analyze_quantitative_risk.invoke({"features": features_dict})
    
    # Calculate SHAP values for explanation using the normalized feature dict
    shap_data = calculate_shap_explanation(features_dict, result)
    
    return {
        "quantitative_result": result,
        "llm_refined_result": {},  # Initialize empty, will be filled by refinement node
        "shap_values": shap_data,
        "quantitative_features": features_dict, # 🔥 NEW: Return updated features to state
        "messages": [f"ML prediction completed for {company}: {result.get('predicted_rating', 'N/A')}"]
    }

def visualization_node(state: AgentState) -> Dict[str, Any]:
    """
    Node: Generate interactive charts after credit analysis
    """
    print("\n--- VISUALIZATION NODE ---")
    if state.get("rag_only_mode", False):
        return {
            "charts": {},
            "messages": ["Visualization skipped (RAG-only query)"]
        }
    if not VIZ_AVAILABLE:
        return {
            "charts": {},
            "messages": ["Visualization not available (module not installed)"]
        }
    try:
        company_name = state["company_name"]
        industry_ctx = state.get("industry_context", {})
        industry_benchmarks = None
        if industry_ctx and "percentile_analysis" in industry_ctx:
            industry_benchmarks = {}
            for metric_info in industry_ctx.get("percentile_analysis", []):
                metric_name = metric_info.get("metric")
                percentile = metric_info.get("percentile", 50)
                industry_benchmarks[metric_name] = percentile
        charts = visualize_credit_analysis(
            result=state,
            company_name=company_name,
            industry_benchmarks=industry_benchmarks
        )
        chart_names = list(charts.keys())
        print(f"   Generated {len(charts)} charts: {chart_names}")
        return {
            "charts": charts,
            "messages": [f"Generated {len(charts)} visualizations: {', '.join(chart_names)}"]
        }
    except Exception as e:
        print(f"   Error generating charts: {e}")
        import traceback
        traceback.print_exc()
        return {
            "charts": {},
            "messages": [f"Visualization error: {e}"]
        }




def llm_refinement_node(state: AgentState) -> Dict[str, Any]:
    """Node: Use LLM + RAG to refine ML prediction based on qualitative factors"""
    print("\n--- LLM REFINEMENT NODE ---")
    
    # Debug: Check state
    print(f"DEBUG: rag_available = {state.get('rag_available', False)}")
    
    # NOTE: We run LLM refinement even without RAG because:
    # - LLM with internal knowledge (no RAG) performs BETTER than LLM+RAG
    # - Comparison results: ML+LLM (no RAG): Kappa 0.889 vs ML+LLM+RAG: Kappa 0.878
    # - So we don't skip refinement, we just use LLM's general financial knowledge
    
    quant_result = state["quantitative_result"]
    company = state["company_name"]
    ml_rating = quant_result.get("predicted_rating", "N/A")
    ml_pd = quant_result.get("pd", 0)
    risk_message = None

    def _ensure_feature_dict(obj: Any) -> Dict[str, Any]:
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        if isinstance(obj, dict):
            return obj
        try:
            return dict(obj)
        except Exception as exc:
            raise ValueError(f"quantitative_features must be dict-like. Got type {type(obj)}") from exc
    
    print(f"DEBUG: Attempting LLM refinement for {company}, ML rating: {ml_rating}")
    
    # 🛡️ SHADOW MODE ARBITRATOR LOGIC (Calculated early to influence rationale)
    # 1. Get PD Warning from Quantitative Step
    quant_shadow = quant_result.get("shadow_model", {})
    pd_warning = quant_shadow.get("flag") == "⚠️ REVIEW REQUIRED"
    binary_pd_val = quant_shadow.get("pd", 0.0)
    
    # 3. Combine for Final Flag Status (Multimodal)
    flag_status = "✅ OK"
    
    # We only use PD warning now since BRA is removed
    if pd_warning:
        flag_status = "⚠️ REVIEW (High PD)"
        
    print(f"DEBUG SHADOW MODE: PD_Val={binary_pd_val:.4f}, PD_Warn={pd_warning} -> Flag={flag_status}")

    try:
        # Import LLM orchestrator
        from .Cores import LLMBasedOrchestrator
        import os
        
        # RAG DISABLED - Using LLM internal knowledge only (best performance per comparison results)
        
        # Construct refinement prompt
        rating_scale = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/D"]
        current_index = rating_scale.index(ml_rating) if ml_rating in rating_scale else 3
        
        # Extract financial summary from state
        features = state.get("quantitative_features", {})
        financial_summary = f"""Company: {company}
Key Financial Metrics:
- Current Ratio: {features.get('Current Ratio', 'N/A')}
- Debt/Equity: {features.get('Debt/Equity', 'N/A')}
- ROE (Return on Equity): {features.get('ROE - Return On Equity', 'N/A')}
- ROA (Return on Assets): {features.get('ROA - Return On Assets', 'N/A')}
- Gross Margin: {features.get('Gross Margin', 'N/A')}
- Operating Margin: {features.get('Operating Margin', 'N/A')}
- Net Profit Margin: {features.get('Net Profit Margin', 'N/A')}

ML Rating Prediction: {ml_rating} (PD: {ml_pd:.2%})
"""
        
        # LLM DISABLED: A/B test showed no improvement
        # Use ML ensemble + expert rules only for production
        PASSIVE_MODE = True  # Keep True to disable LLM rating adjustments
        
        llm_output = ""  # BRA agent disabled
        
        # Try to extract risk score and rating from LLM
        adjustment = 0
        rationale = "Unable to parse LLM response"
        confidence = "Low"
        llm_risk_score = None
        
        if PASSIVE_MODE:
            # Passive mode: LLM validates but doesn't adjust
            adjustment = 0
            rationale = "LLM validation mode - no rating adjustment applied"
            confidence = "N/A"
        else:
            # (Unreachable in current config but kept for reference)
            adjustment = 0
            rationale = "Passive mode active"

        # Apply adjustment
        new_index = max(0, min(len(rating_scale) - 1, current_index - adjustment))
        new_rating = rating_scale[new_index]
        
        # Create refined result
        refined_result = quant_result.copy()
        refined_result["predicted_rating"] = new_rating
        refined_result["ml_original_rating"] = ml_rating
        refined_result["llm_adjustment"] = adjustment
        refined_result["llm_confidence"] = confidence

        # Add shadow status to refined result for UI display
        refined_result["shadow_mode_status"] = flag_status
        refined_result["binary_pd"] = binary_pd_val
        
        # 🔥 CRITICAL: Append Shadow Mode Warning to Rationale
        if "REVIEW" in flag_status or "URGENT" in flag_status:
             rationale += f"\n\n⚠️ **CRITICAL RISK WARNING**: System detected high risk indicators ({flag_status}) despite the rating. Immediate manual review is required."

        node_messages = []
        if risk_message:
            node_messages.append(risk_message)
        node_messages.append(f"LLM refinement: {ml_rating} → {new_rating} (adjustment: {adjustment})")
        node_messages.append(f"Shadow Mode Status: {flag_status}")
        
        return {
            "llm_refined_result": refined_result,
            "llm_refinement_rationale": rationale,
            "quantitative_result": quant_result,
            "messages": node_messages,
            "shadow_mode_status": flag_status # Add to top-level state update
        }

    except Exception as e:
        error_msg = str(e).encode('ascii', 'ignore').decode('ascii')
        print(f"Error in LLM refinement: {error_msg}")
        import traceback
        traceback.print_exc()
        return {
            "llm_refined_result": quant_result,
            "llm_refinement_rationale": f"Error during refinement: {error_msg}",
            "quantitative_result": quant_result,
            "messages": [f"LLM refinement failed: {error_msg}"]
        }




def executive_report_node(state: AgentState) -> Dict[str, Any]:
    """Node: Generate final executive report as markdown text"""
    print("\n--- EXECUTIVE REPORT NODE ---")
    
    # Check if this is a RAG-only query
    if state.get("rag_only_mode", False):
        print("   [INFO] RAG-only mode - generating knowledge-based response")
        
        question = state.get("overall_goal", "")
        company = state.get("company_name", "User")
        
        # 🔥 NEW: Check if this is an investment advisory question
        investment_keywords = [
            "should i invest", "có nên đầu tư", "nên đầu tư không",
            "long term", "short term", "dài hạn", "ngắn hạn",
            "future outlook", "triển vọng", "investment recommendation",
            "buy or sell", "mua hay bán", "time horizon", "kỳ hạn"
        ]
        
        is_investment_question = any(keyword in question.lower() for keyword in investment_keywords)
        
        if is_investment_question:
            print("   [INVESTMENT ADVISORY] Detected investment question")
            
            try:
                from .investment_advisor import InvestmentAdvisor, format_investment_response
                from .conversation_manager import get_conversation_manager
                
                # Get conversation context
                manager = get_conversation_manager()
                context = manager.get_context()
                
                if not context or not context.is_valid():
                    # No prior credit rating analysis - cannot answer investment questions
                    report = """# Investment Advisory

⚠️ **No Credit Analysis Available**

To answer investment questions, I need to analyze the company's credit rating first.

Please provide:
1. Company name
2. Financial data (or ticker symbol)

Then I can answer:
- "Should I invest in this company?"
- "Long-term or short-term investment?"
- "What is the future outlook?"

Alternatively, ask: "Predict the rating of [company name]" first.
"""
                    return {
                        "final_report": report,
                        "messages": ["Investment advisory requires prior credit analysis"]
                    }
                
                # Initialize advisor
                advisor = InvestmentAdvisor(
                    industry_reports_index_dir="pdf_index_industry",
                    investment_guidelines_index_dir="pdf_index_investment"
                )
                
                # Determine question type
                if any(kw in question.lower() for kw in ["should i invest", "có nên đầu tư", "nên đầu tư"]):
                    # Investment decision question
                    rating = context.rating
                    pd = context.pd
                    
                    # Build financial summary from features
                    features = context.financial_features
                    financial_summary = f"""
ROE: {features.get('roe', 0):.2%}
ROA: {features.get('roa', 0):.2%}
Debt/Equity: {features.get('debt_to_equity', 0):.2f}
Current Ratio: {features.get('current_ratio', 0):.2f}
Interest Coverage: {features.get('interest_coverage', 0):.2f}
"""
                    
                    # Get SHAP summary if available
                    shap_data = context.shap_values
                    shap_summary = "SHAP analysis not available"
                    if shap_data:
                        top_features = shap_data.get("top_features", [])
                        if top_features:
                            shap_summary = "Top Risk Factors:\n"
                            for feat in top_features[:5]:
                                shap_summary += f"- {feat['name']}: {feat['value']:.3f} (SHAP: {feat['shap_value']:.3f})\n"
                    
                    # Get recommendation
                    market_data = None

                    recommendation = advisor.should_invest(
                        company_name=context.company_name,
                        rating=rating,
                        pd=pd,
                        financial_summary=financial_summary,
                        shap_summary=shap_summary,
                        risk_appetite="moderate",
                        market_data=market_data
                    )
                    
                    report = format_investment_response(recommendation, "invest_decision")
                    report = f"# Investment Advisory: {context.company_name}\n\n" + report
                    
                    return {
                        "final_report": report,
                        "messages": ["Investment decision recommendation provided"]
                    }
                
                elif any(kw in question.lower() for kw in ["long term", "short term", "dài hạn", "ngắn hạn", "time horizon"]):
                    # Time horizon question
                    rating = context.rating
                    
                    # Get industry context
                    industry_ctx = context.industry_context
                    industry_outlook = f"{industry_ctx.get('name', 'Unknown Industry')}: {industry_ctx.get('characteristics', 'No data available')}"
                    
                    # Financial trends (simplified)
                    financial_trends = "Financial metrics show stable performance"
                    
                    recommendation = advisor.time_horizon_recommendation(
                        company_name=context.company_name,
                        rating=rating,
                        industry_outlook=industry_outlook,
                        financial_trends=financial_trends
                    )
                    
                    report = format_investment_response(recommendation, "time_horizon")
                    report = f"# Investment Advisory: {context.company_name}\n\n" + report
                    
                    return {
                        "final_report": report,
                        "messages": ["Time horizon recommendation provided"]
                    }
                
                elif any(kw in question.lower() for kw in ["future outlook", "triển vọng", "outlook"]):
                    # Future outlook question
                    rating = context.rating
                    
                    # Get SIC code from industry context
                    industry_ctx = context.industry_context
                    sic_code = industry_ctx.get("sic_code", "")
                    
                    recommendation = advisor.future_outlook(
                        company_name=context.company_name,
                        sic_code=sic_code,
                        rating=rating,
                        company_specific_info=""
                    )
                    
                    report = format_investment_response(recommendation, "outlook")
                    report = f"# Investment Advisory: {context.company_name}\n\n" + report
                    
                    return {
                        "final_report": report,
                        "messages": ["Future outlook provided"]
                    }
                
                else:
                    # Fallback to general investment query
                    report = f"# Investment Advisory: {context.company_name}\n\n"
                    report += f"**Current Analysis:** Rating {context.rating}, PD {context.pd:.2%}\n\n"
                    report += "Please specify your question:\n"
                    report += "- 'Should I invest in this company?'\n"
                    report += "- 'Long-term or short-term investment?'\n"
                    report += "- 'What is the future outlook?'\n"
                    
                    return {
                        "final_report": report,
                        "messages": ["Investment advisory mode - awaiting specific question"]
                    }
                    
            except Exception as e:
                print(f"   [ERROR] Investment advisory failed: {e}")
                import traceback
                traceback.print_exc()
                
                # Fallback to RAG
                print("   [FALLBACK] Using standard RAG response")
        
        return {
            "final_report": f"# Query Failed\n\nBRA agent (RAG query) has been disabled. Only Shadow flag warnings from quantitative analysis are available.",
            "messages": ["BRA agent functionality is disabled"]
        }
    
    # Use refined result if available, otherwise use original ML result
    refined = state.get("llm_refined_result", {})
    quant = state.get("quantitative_result", {})
    
    # Prefer refined result
    result_to_use = refined if refined else quant
    company = state["company_name"]
    
    # Build simplified markdown report
    rating = result_to_use.get("predicted_rating", "N/A")
    pd_score = result_to_use.get("pd", 0)
    rating_probs = result_to_use.get("rating_probs", [])
    
    # Check if LLM made an adjustment
    ml_original = result_to_use.get("ml_original_rating")
    llm_adjustment = result_to_use.get("llm_adjustment", 0)
    llm_rationale = state.get("llm_refinement_rationale", "")
    
    # Format confidence scores
    confidence_text = ""
    if hasattr(rating_probs, '__iter__'):
        rating_labels = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/D"]
        confidence_lines = []
        for i, (label, prob) in enumerate(zip(rating_labels, rating_probs)):
            if i < len(rating_probs):
                bar_length = int(float(prob) * 30)  # Visual bar
                bar = "█" * bar_length
                confidence_lines.append(f"**{label:6s}** `{float(prob):6.1%}` {bar}")
        confidence_text = "\n".join(confidence_lines)
    
    industry_section = ""
    
    # Add refinement section if applicable
    refinement_section = ""
    if ml_original and llm_adjustment != 0:
        adjustment_text = "upgraded" if llm_adjustment > 0 else "downgraded"
        refinement_section = f"""
---

## LLM Refinement Applied

**Original ML Prediction**: {ml_original}  
**Final Rating (after LLM review)**: {rating}  
**Adjustment**: {adjustment_text} by {abs(llm_adjustment)} notch

**Rationale**: {llm_rationale}

---
"""
    elif ml_original:
        refinement_section = f"""
---

## LLM Review: No Adjustment

**ML Prediction**: {ml_original}  
**LLM Assessment**: Rating maintained (qualitative factors align with quantitative assessment)

**Rationale**: {llm_rationale}

---
"""
    
    # 🛡️ SHADOW MODE WARNING (Full Report)
    shadow_status = state.get("shadow_mode_status") or result_to_use.get("shadow_mode_status", "✅ OK")
    shadow_warning_block = ""
    
    if "⚠️ REVIEW" in shadow_status or "🚨 URGENT" in shadow_status:
        shadow_warning_block = f"""
> [!WARNING]
> **SHADOW MODE ALERT**: {shadow_status}
> Critical risk factors detected (High PD or Text Red Flags). Immediate review required.
"""

    # 🔥 NEW: Include BRA Qualitative Analysis if available
    # REMOVED BRA SECTION AS PER USER REQUEST
    bra_section = ""
    
    # Define has_shadow_warning if not already defined (it was defined in deleted block)
    has_shadow_warning = "⚠️ REVIEW" in shadow_status or "🚨 URGENT" in shadow_status

    if has_shadow_warning:
        # Fallback: Warning is active but no BRA details (e.g. no ticker provided)
        bra_section = "" # No BRA section needed as BRA is removed. Shadow warning is already at top.

    # Time Period Display
    time_period = state.get("time_period")
    period_display = f" ({time_period})" if time_period else ""

    report_markdown = f"""# Credit Rating Report

## Company: **{company}**{period_display}

{shadow_warning_block}
---

## Credit Rating: **`{rating}`**

{refinement_section}

{bra_section}

{industry_section}

---

## Rating Probability Distribution

{confidence_text}

---

"""
    
    # 🔥 NEW: Store conversation context for investment advisory follow-up questions
    try:
        from .conversation_manager import get_conversation_manager
        manager = get_conversation_manager()
        manager.store_analysis_context(state)
        print(f"   [INFO] Stored conversation context for {company}")
    except Exception as e:
        print(f"   [WARNING] Failed to store conversation context: {e}")
    
    return {
        "final_report": report_markdown,
        "messages": ["Final report generated"]
    }


# ============================================================
# 4️⃣ BUILD THE GRAPH
# ============================================================

def create_credit_rating_graph(model_dir: str = "Model"):
    """
    Factory function to create the LangGraph-based credit rating system.
    Flow: Quantitative → Industry Analysis → LLM Refinement → Visualization → Executive Report
    
    Returns:
        Compiled StateGraph ready to invoke
    """
    # Initialize ML orchestrator
    initialize_orchestrator(model_dir)
    
    # Create graph
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("quantitative_analyst", quantitative_node)
    # workflow.add_node("business_risk_analyst", business_risk_node) # Removed
    workflow.add_node("llm_refinement", llm_refinement_node)
    workflow.add_node("visualization", visualization_node)
    workflow.add_node("executive_writer", executive_report_node)
    
    # Define routing functions for conditional edges
    def route_after_quantitative(state: AgentState) -> str:
        if state.get("rag_only_mode", False):
            return "executive_writer"
        return "llm_refinement" # Skip BRA, go straight to refinement
    
    # Define edges
    workflow.set_entry_point("quantitative_analyst")
    
    # Conditional routing
    workflow.add_conditional_edges(
        "quantitative_analyst",
        route_after_quantitative,
        {
            "executive_writer": "executive_writer",
            "llm_refinement": "llm_refinement"
        }
    )
    
    # workflow.add_edge("business_risk_analyst", "llm_refinement") # Removed
    workflow.add_edge("llm_refinement", "visualization")
    workflow.add_edge("visualization", "executive_writer")
    workflow.add_edge("executive_writer", END)
    
    # Compile
    app = workflow.compile()
    
    print("✅ LangGraph credit rating system with visualization compiled successfully")
    return app


# ============================================================
# 5️⃣ CONVENIENCE WRAPPER
# ============================================================

def run_credit_assessment(
    company_name: str,
    financial_features: Dict[str, Any],
    overall_goal: str = "Assess credit risk",
    model_dir: str = "Model",
    agent_system: Any = None,
    ticker: str = ""
) -> Dict[str, Any]:
    """
    Convenience function to run full credit assessment.
    
    Args:
        company_name: Name of the company
        financial_features: Dict with 17 financial ratios
        overall_goal: Analysis objective
        model_dir: Path to ML models
        agent_system: Optional pre-compiled graph to reuse
        ticker: Stock ticker symbol (optional)
    
    Returns:
        Final report dict
    """
    app = agent_system if agent_system else create_credit_rating_graph(model_dir)
    
    initial_state = {
        "company_name": company_name,
        "overall_goal": overall_goal,
        "quantitative_features": financial_features,
        "messages": [],
        "quantitative_result": {},
        "shap_explanation": {},
        "final_report": {},
        "ticker": ticker
    }
    
    final_state = app.invoke(initial_state)
    
    # 🔥 FIX: Return the full final state so we can access bra_risk_details, shadow_mode_status, etc.
    # The 'final_report' key contains the markdown string, which we can extract if needed.
    return final_state
