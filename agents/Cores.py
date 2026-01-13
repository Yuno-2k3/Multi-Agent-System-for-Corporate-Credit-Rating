"""Combined orchestrators module.

Contains:
- QuantitativeRiskOrchestrator: ML specialists + meta model (copied from quantitative_risk_orchestrator.py)
- LLMBasedOrchestrator: plans and runs agents and synthesizes results
- ExecutiveAgent: top-level orchestrator that runs quantitative + qualitative and synthesizes final report

This file is a convenience consolidation so callers can import everything from one module.
"""
from __future__ import annotations

import joblib
from pathlib import Path
from typing import Sequence, Dict, Any, List, Tuple
import os

import warnings
import json
import numpy as np
import pandas as pd
import shutil

from .specialist import SpecialistAgent
from .llm_utils import call_llm
from .prompt_templates import (
    LLM_ORCHESTRATOR_PLANNING_PROMPT_EN,
    LLM_ORCHESTRATOR_SUMMARY_PROMPT_EN,
    EXECUTIVE_AGENT_FINAL_REPORT_PROMPT_EN,
)

# Import expert override rules
try:
    from .overrides import apply_hard_overrides
    EXPERT_RULES_AVAILABLE = True
except ImportError:
    EXPERT_RULES_AVAILABLE = False
    warnings.warn("Expert override rules not available. Install overrides.py for production use.")

# 🔇 Silent mode - Suppress all logs when running from Streamlit UI
SILENT_MODE = os.environ.get('CREDIT_AGENT_SILENT', 'false').lower() == 'true'

def _log(message: str):
    """Internal logging that respects silent mode"""
    if not SILENT_MODE:
        print(message)

def _warn(message: str, category=UserWarning):
    """Internal warning that respects silent mode"""
    if not SILENT_MODE:
        warnings.warn(message, category)


class QuantitativeRiskOrchestrator:
    """Orchestrator for quantitative credit risk analysis using ML specialist agents.

    Mirrors the original OrchestratorAgent behavior but kept here for consolidation.
    """

    features_order = [
        "SIC Code",
        "Current Ratio",
        "Long-term Debt / Capital",
        "Debt/Equity Ratio",
        "Gross Margin",
        "Operating Margin",
        "EBIT Margin",
        "EBITDA Margin",
        "Pre-Tax Profit Margin",
        "Net Profit Margin",
        "Asset Turnover",
        "ROE - Return On Equity",
        "Return On Tangible Equity",
        "ROA - Return On Assets",
        "ROI - Return On Investment",
        "Operating Cash Flow Per Share",
        "Free Cash Flow Per Share",
    ]

    # 🎯 Investment Zone Classification (added Nov 2025)
    INVESTMENT_ZONES = {
        'AAA': 'PRIME_INVESTMENT',
        'AA': 'HIGH_GRADE_INVESTMENT',
        'A': 'UPPER_MEDIUM_GRADE',
        'BBB': 'LOWER_MEDIUM_GRADE',  # Last investment grade
        'BB': 'NON_INVESTMENT_SPECULATIVE',  # First junk bond
        'B': 'HIGHLY_SPECULATIVE',
        'CCC/D': 'SUBSTANTIAL_RISK',
    }

    ZONE_DESCRIPTIONS = {
        'PRIME_INVESTMENT': 'Prime Investment Grade - Highest quality, minimal risk',
        'HIGH_GRADE_INVESTMENT': 'High Grade Investment - Very strong creditworthiness',
        'UPPER_MEDIUM_GRADE': 'Upper Medium Grade - Strong payment capacity',
        'LOWER_MEDIUM_GRADE': 'Lower Medium Grade - Adequate protection, sensitive to adverse conditions',
        'NON_INVESTMENT_SPECULATIVE': 'Non-Investment Grade - Speculative, significant credit risk',
        'HIGHLY_SPECULATIVE': 'Highly Speculative - High default risk',
        'SUBSTANTIAL_RISK': 'Substantial Risk - Very high default probability or in default',
    }

    INVESTMENT_RECOMMENDATIONS = {
        'PRIME_INVESTMENT': 'STRONGLY RECOMMEND - Safe for conservative portfolios',
        'HIGH_GRADE_INVESTMENT': 'RECOMMEND - Suitable for most institutional investors',
        'UPPER_MEDIUM_GRADE': 'RECOMMEND WITH CAUTION - Monitor economic conditions',
        'LOWER_MEDIUM_GRADE': 'CONDITIONAL - Last tier of investment grade, requires close monitoring',
        'NON_INVESTMENT_SPECULATIVE': 'HIGH RISK - Only for aggressive portfolios, expect volatility',
        'HIGHLY_SPECULATIVE': 'VERY HIGH RISK - Distressed debt specialists only',
        'SUBSTANTIAL_RISK': 'EXTREME RISK - Likely default or bankruptcy, avoid investment',
    }

    percent_like_features = {
        "Gross Margin",
        "Operating Margin",
        "EBIT Margin",
        "EBITDA Margin",
        "Pre-Tax Profit Margin",
        "Net Profit Margin",
        "ROE - Return On Equity",
        "Return On Tangible Equity",
        "ROA - Return On Assets",
        "ROI - Return On Investment",
    }

    def __init__(
        self,
        model_paths: Dict[str, str],
        scaler_path: str | None = None,
        meta_model_path: str | None = None,
        stacking_model_path: str | None = None,
        legacy_meta_model_path: str | None = None,
    ):
        self.model_paths = model_paths
        self.project_root = Path(__file__).resolve().parents[1]
        self.model_root = self.project_root / "Model"

        self.scaler = self._load_scaler(scaler_path)
        self.feature_names = self._load_feature_names()
        self.meta_model = self._load_meta(meta_model_path)
        self.meta_model_goc = self._load_meta_goc(legacy_meta_model_path)
        self.meta_model_goc = self._load_meta_goc(legacy_meta_model_path)
        self.anchor_model = self._load_anchor_model(stacking_model_path)
        
        # 🔥 NEW: Load Binary PD Shadow Model
        self.binary_pd_model = self._load_binary_pd_model()
        self.binary_pd_thresholds = self._load_binary_pd_thresholds()

        self.rating_labels = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/D"]

        # Load specialist agents - support both short and long key names
        self.agent_L = SpecialistAgent(self.model_paths.get("L") or self.model_paths.get("liquidity"))
        self.agent_P = SpecialistAgent(self.model_paths.get("P") or self.model_paths.get("profitability"))
        self.agent_CF = SpecialistAgent(self.model_paths.get("CF") or self.model_paths.get("cashflow"))
        self.agent_C = SpecialistAgent(self.model_paths.get("C") or self.model_paths.get("activity"))
        
        # Critical check: warn if scaler not loaded
        if self.scaler is None:
            _warn("CRITICAL: Scaler not loaded! Predictions will be inaccurate.")

    def _load_scaler(self, path: str | None):
        candidates = []
        if path is not None:
            candidates.append(Path(path))
        candidates.extend([
            self.model_root / "scaler.pkl",
            self.model_root / "models" / "scaler.pkl",
            self.model_root / "scaler.joblib",
            self.model_root / "models" / "scaler.joblib",
        ])

        for p in candidates:
            if p is None:
                continue
            try:
                p = Path(p)
                if not p.exists():
                    continue
                scaler = joblib.load(p)
                return scaler
            except Exception as e:
                _warn(f"Failed to load scaler from {p}: {e}")
                continue
        return None

    def _load_meta(self, path: str | None):
        candidates = []
        if path is not None:
            candidates.append(Path(path))
        candidates.extend([
            self.model_root / "mas_agent_CRA_LGBM.pkl",
            self.model_root / "mas_agent_CRA.pkl",
            self.model_root / "models" / "mas_agent_CRA_LGBM.pkl",
        ])

        for p in candidates:
            try:
                p = Path(p)
                if not p.exists():
                    continue
                mm = joblib.load(p)
                return mm
            except Exception as e:
                _warn(f"Failed to load meta model from {p}: {e}")
                continue
        return None

    def _load_meta_goc(self, path: str | None):
        candidates = []
        if path is not None:
            candidates.append(Path(path))
        candidates.extend([
            self.model_root / "mas_agent_CRA.pkl",
            self.model_root / "models" / "mas_agent_CRA.pkl",
        ])

        for p in candidates:
            try:
                p = Path(p)
                if not p.exists():
                    continue
                model = joblib.load(p)
                print(f"[OK] Loaded Meta_Goc (legacy CRA) from: {p}")
                return model
            except Exception as e:
                warnings.warn(f"Failed to load legacy meta model from {p}: {e}")
                continue
        
        warnings.warn("Meta_Goc (mas_agent_CRA.pkl) not found. 3-way ensemble will be disabled. System will use 2-way ensemble (Anchor + Meta_NC) instead.")
        return None

    def _load_anchor_model(self, path: str | None):
        candidates = []
        if path is not None:
            candidates.append(Path(path))
        candidates.extend([
            self.model_root / "model_stacking_LGBM_RF_CAT.pkl",
            self.model_root / "models" / "model_stacking_LGBM_RF_CAT.pkl",
        ])

        for p in candidates:
            try:
                p = Path(p)
                if not p.exists():
                    continue
                return joblib.load(p)
            except Exception as e:
                warnings.warn(f"Failed to load stacking anchor from {p}: {e}")
                continue
        warnings.warn("Stacking anchor model not found. Falling back to meta-model output only.")
        warnings.warn("Stacking anchor model not found. Falling back to meta-model output only.")
        return None

    def _load_binary_pd_model(self):
        """Load the binary PD shadow model"""
        p = self.model_root / "model_binary_pd.pkl"
        try:
            if p.exists():
                return joblib.load(p)
        except Exception as e:
            _warn(f"Failed to load binary PD model: {e}")
        return None

    def _load_binary_pd_thresholds(self):
        """Load the binary PD thresholds"""
        p = self.model_root / "binary_pd_thresholds.pkl"
        try:
            if p.exists():
                return joblib.load(p)
        except Exception as e:
            _warn(f"Failed to load binary PD thresholds: {e}")
        return None

    def _load_feature_names(self):
        candidates = [
            self.model_root / "feature_names.pkl",
            self.model_root / "models" / "feature_names.pkl",
        ]
        for p in candidates:
            try:
                p = Path(p)
                if not p.exists():
                    continue
                fn = joblib.load(p)
                if isinstance(fn, (list, tuple)):
                    return list(fn)
            except Exception as e:
                warnings.warn(f"Failed to load feature_names from {p}: {e}")
                continue
        return None

    def _prepare_input(self, raw: Sequence[float] | pd.Series) -> np.ndarray:
        if isinstance(raw, pd.Series):
            order = self.features_order
            if self.feature_names is not None:
                order = self.feature_names
            arr = raw.reindex(order).values.astype(float)
        else:
            arr = np.asarray(raw, dtype=float)
        if arr.shape[0] != 17:
            raise ValueError("Input must contain 17 features (raw). Got %d" % arr.shape[0])
        
        # Ensure 2D shape for scaler
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
            
        if self.scaler is not None:
            try:
                scaled_arr = self.scaler.transform(arr)
                return scaled_arr.ravel()
            except Exception as e:
                warnings.warn(f"Scaler transformation failed: {e}. Using raw input - predictions will be wrong!")
                return arr.ravel()
        else:
            warnings.warn("WARNING: Scaler is NOT loaded! Using raw input - predictions will be wrong!")
            return arr.ravel()
    

    def evaluate(
        self,
        raw_features: Sequence[float] | pd.Series | Dict[str, Any],  # 🔥 Accept dict/JSON input
        risk_signal: str | None = None,
        company_name: str | None = None,
    ) -> Dict[str, Any]:
        # 🔥 NEW: Auto-map dict/JSON to ordered features (flexible input from UI)
        feature_order = self.feature_names if self.feature_names is not None else self.features_order

        # ========================================================================
        # CRITICAL: Get RAW features BEFORE preprocessing for expert rules
        # Expert rules expect DECIMAL format (ROE=0.48, not 48%)
        # ========================================================================
        raw_features_for_rules = _coerce_to_series(raw_features, self.features_order)
        
        raw_series, x17, x17_df = self._preprocess_features(raw_features)
        
        # ========================================================================
        # PRE-COMPUTE SPECIALISTS for SHAP (needed even if expert rule triggers)
        # ========================================================================
        # Feature groups matching training
        features_L = ['Current Ratio', 'Long-term Debt / Capital', 'Debt/Equity Ratio']
        features_P = ['Gross Margin', 'Operating Margin', 'EBIT Margin', 'EBITDA Margin',
                      'Pre-Tax Profit Margin', 'Net Profit Margin', 'ROE - Return On Equity',
                      'Return On Tangible Equity', 'ROA - Return On Assets', 'ROI - Return On Investment']
        features_CF = ['Operating Cash Flow Per Share', 'Free Cash Flow Per Share']
        features_C = ['SIC Code', 'Asset Turnover']
        
        # Extract features for each specialist
        group_L_df = x17_df[features_L]
        group_P_df = x17_df[features_P]
        group_CF_df = x17_df[features_CF]
        group_C_df = x17_df[features_C]

        # Get specialist predictions (7 classes each)
        p_L = np.asarray(self.agent_L.predict_proba(group_L_df)).ravel()
        p_P = np.asarray(self.agent_P.predict_proba(group_P_df)).ravel()
        p_CF = np.asarray(self.agent_CF.predict_proba(group_CF_df)).ravel()
        p_C = np.asarray(self.agent_C.predict_proba(group_C_df)).ravel()

        # Concatenate to 28 meta features (7x4)
        meta = np.concatenate([p_L, p_P, p_CF, p_C])
        
        # ========================================================================
        # PRIORITY 0: EXPERT RULE OVERRIDES (HIGHEST - Before ML prediction)
        # ========================================================================
        if EXPERT_RULES_AVAILABLE:
            # Convert RAW series to dict for expert rules (BEFORE normalize/clip)
            features_dict = raw_features_for_rules.to_dict()
            override_rating, override_reason = apply_hard_overrides(features_dict)
            
            if override_rating:
                # Expert rule triggered - Return immediately with high confidence
                final_idx = self.rating_labels.index(override_rating)
                
                # Build probability distribution
                final_proba = np.zeros(len(self.rating_labels))
                final_proba[final_idx] = 0.92  # Very high confidence
                if final_idx > 0:
                    final_proba[final_idx - 1] = 0.05
                if final_idx < len(self.rating_labels) - 1:
                    final_proba[final_idx + 1] = 0.03
                final_proba /= final_proba.sum()
                
                # PD estimate based on rating (Updated to realistic 1-year benchmarks)
                pd_estimates = {
                    "AAA": 0.0001, "AA": 0.0005, "A": 0.001, "BBB": 0.005,
                    "BB": 0.015, "B": 0.05, "CCC/D": 0.25
                }
                pd_score = pd_estimates.get(override_rating, 0.5)
                
                # Investment zone info
                investment_zone = self.INVESTMENT_ZONES.get(override_rating, 'UNKNOWN')
                zone_description = self.ZONE_DESCRIPTIONS.get(investment_zone, 'Unknown')
                investment_recommendation = self.INVESTMENT_RECOMMENDATIONS.get(investment_zone, 'N/A')
                is_investment_grade = override_rating in ['AAA', 'AA', 'A', 'BBB']
                
                # Build specialists dict for transparency
                specialists_dict = {
                    "liquidity": {"probs": p_L.tolist(), "rating": self.rating_labels[int(np.argmax(p_L))]},
                    "profitability": {"probs": p_P.tolist(), "rating": self.rating_labels[int(np.argmax(p_P))]},
                    "cashflow": {"probs": p_CF.tolist(), "rating": self.rating_labels[int(np.argmax(p_CF))]},
                    "activity": {"probs": p_C.tolist(), "rating": self.rating_labels[int(np.argmax(p_C))]}
                }
                
                return {
                    "meta_features": meta,  # ✅ FIXED: Return 28 meta features (7x4 specialists) for SHAP
                    "specialists": specialists_dict,
                    "rating_probs": final_proba,
                    "predicted_rating": override_rating,
                    "predicted_rating_index": final_idx,
                    "pd": pd_score,
                    "investment_zone": investment_zone,
                    "zone_description": zone_description,
                    "is_investment_grade": is_investment_grade,
                    "investment_recommendation": investment_recommendation,
                    "core_engine_trace": {
                        "override_applied": True,
                        "override_reason": override_reason,
                        "method": "EXPERT_RULE",
                        "confidence": 0.92,
                        "flag": "EXPERT_OVERRIDE"
                    }
                }
        
        # ========================================================================
        # Continue with ML prediction if no expert rule triggered
        # ========================================================================
        class_count = len(self.rating_labels)
        confidence_threshold = 0.35
        
        # Use external risk_signal if provided
        effective_risk_signal = risk_signal
        
        # Continue with ML prediction (Pure ML - No LLM)

        anchor_probs = None
        anchor_idx = None
        anchor_conf = 0.0
        if self.anchor_model is not None:
            try:
                anchor_probs = np.asarray(self.anchor_model.predict_proba(x17_df)).ravel()
                anchor_idx = int(np.argmax(anchor_probs))
                anchor_conf = float(anchor_probs[anchor_idx])
            except Exception as e:
                _warn(f"Failed to get prediction from stacking anchor: {e}")
                anchor_probs = None
        
        # NOTE: Specialists (p_L, p_P, p_CF, p_C) and meta already computed above
        # This avoids duplicate computation when expert rules don't trigger

        # Meta-model (nâng cấp) probabilities
        rating_probs_meta = None
        idx_meta_nc = None
        if self.meta_model is not None:
            try:
                probs = self.meta_model.predict_proba(meta.reshape(1, -1))
                rating_probs_meta = np.asarray(probs).ravel()
                idx_meta_nc = int(np.argmax(rating_probs_meta))
            except Exception as e:
                _warn(f"Meta model (LGBM) failed, falling back to ensemble average: {e}")

        if rating_probs_meta is None:
            rating_probs_meta = (p_L + p_P + p_CF + p_C) / 4.0
            idx_meta_nc = int(np.argmax(rating_probs_meta))

        # Meta-model gốc (nếu có) chỉ lấy nhãn - CRITICAL for 3-way ensemble
        idx_meta_goc = None
        if self.meta_model_goc is not None:
            try:
                idx_meta_goc = int(self.meta_model_goc.predict(meta.reshape(1, -1))[0])
            except Exception as e:
                _warn(f"Legacy meta model prediction failed: {e}")
                idx_meta_goc = None  # Explicitly set to None on failure
        # NOTE: Do NOT fallback to idx_meta_nc if meta_goc fails
        # This preserves true 3-way ensemble behavior

        # Nếu anchor chưa có (model thiếu) thì lấy meta_probs làm anchor
        if anchor_probs is None:
            anchor_probs = rating_probs_meta.copy()
            anchor_idx = idx_meta_nc
            anchor_conf = float(anchor_probs[anchor_idx])

        anchor_rating = self.rating_labels[anchor_idx] if anchor_idx is not None else None
        meta_rating_nc = self.rating_labels[idx_meta_nc] if idx_meta_nc is not None else None
        meta_rating_goc = self.rating_labels[idx_meta_goc] if idx_meta_goc is not None else None
        class_min = 0
        class_max = class_count - 1

        def is_extreme(idx: int | None) -> bool:
            return idx is not None and (idx == class_min or idx == class_max)

        rule_flags: List[str] = []

        # Logic quyết định cuối
        final_idx = anchor_idx if anchor_idx is not None else idx_meta_nc
        coup_triggered = False
        veto_triggered = False
        ensemble_method = "ANCHOR"  # Track decision method

        # Aggressive overrides for extreme predictions
        if (
            anchor_idx is not None
            and idx_meta_goc is not None
            and is_extreme(idx_meta_goc)
            and abs(idx_meta_goc - anchor_idx) >= 2
            and anchor_conf < (0.55 if idx_meta_goc == class_min else 0.65)
        ):
            final_idx = idx_meta_goc
            coup_triggered = final_idx != anchor_idx
            ensemble_method = "META_GOC_EXTREME_OVERRIDE"
        elif (
            anchor_idx is not None
            and idx_meta_nc is not None
            and is_extreme(idx_meta_nc)
            and abs(idx_meta_nc - anchor_idx) >= 1
            and anchor_conf < 0.45
        ):
            final_idx = idx_meta_nc
            coup_triggered = final_idx != anchor_idx
            ensemble_method = "META_NC_EXTREME_OVERRIDE"

        # 🔥 NEW: 3-WAY ENSEMBLE with special handling for extreme classes
        # Meta_Goc (mas_agent_CRA.pkl) is good at AAA and CCC/D prediction
        # Only use 3-way ensemble if meta_model_goc actually exists and predicted successfully
        override_applied = ensemble_method in {"META_GOC_EXTREME_OVERRIDE", "META_NC_EXTREME_OVERRIDE"}

        if not override_applied and (
            anchor_idx is not None
            and anchor_conf < confidence_threshold
            and idx_meta_goc is not None
            and idx_meta_nc is not None
            and self.meta_model_goc is not None  # 🔥 Ensure model actually exists
        ):
            # Check if Meta_Goc predicts extreme classes (AAA=0 or CCC/D=6)
            is_extreme_goc = idx_meta_goc in [0, 6]
            
            if is_extreme_goc:
                # 🎯 Meta_Goc predicts extreme → optionally override if anchor very weak
                if anchor_conf < confidence_threshold * 0.8:
                    final_idx = idx_meta_goc
                    coup_triggered = True
                    ensemble_method = "EXTREME_OVERRIDE"
                else:
                    weighted_idx = int(round(
                        0.20 * anchor_idx + 
                        0.60 * idx_meta_goc +  # Higher weight for extreme prediction
                        0.20 * idx_meta_nc
                    ))
                    ensemble_method = "EXTREME_WEIGHTED"
            else:
                # Standard 3-way weighted ensemble
                weighted_idx = int(round(
                    0.35 * anchor_idx + 
                    0.35 * idx_meta_goc + 
                    0.30 * idx_meta_nc
                ))
                ensemble_method = "WEIGHTED_3WAY"
            
            weighted_idx = max(0, min(class_count - 1, weighted_idx))
            
            # Trigger coup if there's significant disagreement
            if abs(weighted_idx - anchor_idx) >= 1:
                final_idx = weighted_idx
                coup_triggered = True
            else:
                final_idx = anchor_idx
                ensemble_method = "ANCHOR"
        
        elif not override_applied and anchor_conf < confidence_threshold and idx_meta_goc is not None and self.meta_model_goc is not None:
            # Fallback: Average anchor and meta_goc (only if meta_goc model exists)
            if abs(idx_meta_goc - anchor_idx) >= 1:
                final_idx = int(round((anchor_idx + idx_meta_goc) / 2.0))
                final_idx = max(0, min(class_count - 1, final_idx))
                coup_triggered = True
                ensemble_method = "FALLBACK_GOC"
        elif not override_applied and anchor_conf < confidence_threshold and rating_probs_meta is not None and anchor_probs is not None:
            # Soft blend anchor + meta probabilities when anchor is uncertain
            blended_probs = 0.4 * anchor_probs + 0.6 * rating_probs_meta
            blended_idx = int(np.argmax(blended_probs))
            if blended_idx != anchor_idx:
                coup_triggered = True
            final_idx = blended_idx
            ensemble_method = "DUO_SOFT_BLEND"

        normalized_risk_signal = (effective_risk_signal or "").lower()
        if normalized_risk_signal in {"high risk", "warning", "veto"}:
            veto_triggered = True
            if anchor_idx is not None and final_idx < anchor_idx:
                final_idx = anchor_idx
                ensemble_method = "VETO_OVERRIDE"

        # Meta probability overrides for extremes
        if rating_probs_meta is not None and anchor_idx is not None:
            if rating_probs_meta[0] >= 0.60 and anchor_conf < 0.70:
                final_idx = 0
                coup_triggered = final_idx != anchor_idx
                ensemble_method = "META_PROB_OVERRIDE_AAA"
                rule_flags.append("META_PROB_AAA")
            elif rating_probs_meta[-1] >= 0.60 and anchor_conf < 0.70:
                final_idx = class_max
                coup_triggered = final_idx != anchor_idx
                ensemble_method = "META_PROB_OVERRIDE_CCC"
                rule_flags.append("META_PROB_CCC")

        # Rule-based heuristics on raw financials
        final_idx, heuristic_flags = self._apply_extreme_rules(raw_series, final_idx)
        if heuristic_flags:
            rule_flags.extend(heuristic_flags)
            if anchor_idx is not None and final_idx != anchor_idx:
                coup_triggered = True

        final_rating = self.rating_labels[final_idx] if final_idx is not None else meta_rating_nc
        pd_score = float(anchor_probs[-1]) if anchor_probs is not None and anchor_probs.size else 0.0

        # ========================================================================
        # 🛡️ SHADOW MODEL CHECK (Binary PD)
        # ========================================================================
        shadow_flag = "OK"
        binary_pd_val = 0.0
        
        if self.binary_pd_model is not None:
            try:
                # Binary model (training logic):
                # - Model predicts probability of "Good" class (1)
                # - PD = 1 - Prob(Good)
                # We reproduce exactly that behavior here.
                f_shadow = x17.reshape(1, -1)
                
                pd_val = None
                if hasattr(self.binary_pd_model, "predict_proba"):
                    probs = self.binary_pd_model.predict_proba(f_shadow)[0]
                    prob_good = None
                    
                    # If classes_ is available, pick the probability for class 1 (Good)
                    classes = getattr(self.binary_pd_model, "classes_", None)
                    if classes is not None and len(classes) == 2:
                        try:
                            classes_list = list(classes)
                            if 1 in classes_list:
                                idx_good = classes_list.index(1)
                                prob_good = float(probs[idx_good])
                        except Exception:
                            prob_good = None
                    
                    # Fallback: assume binary [prob_bad, prob_good]
                    if prob_good is None and len(probs) == 2:
                        prob_good = float(probs[1])
                    
                    if prob_good is not None:
                        pd_val = 1.0 - prob_good
                else:
                    # Regression or direct probability output for "Good"
                    prob_good = float(self.binary_pd_model.predict(f_shadow)[0])
                    pd_val = 1.0 - prob_good
                
                if pd_val is not None:
                    binary_pd_val = float(pd_val)
                
                # Fixed shadow threshold (consistent with training MAS logic)
                # SHADOW_THRESHOLD is a PD threshold (e.g., 0.95 ~ CCC/D level)
                SHADOW_THRESHOLD = 0.95
                
                if pd_val is not None:
                    # Logic: If final_idx < 6 (Not CCC/D) AND Binary PD > Threshold -> WARNING
                    # Note: final_idx 0=AAA, 6=CCC/D
                    check_idx = final_idx
                    if check_idx is None and final_rating:
                        try:
                            check_idx = self.rating_labels.index(final_rating)
                        except ValueError:
                            check_idx = None
                    
                    if check_idx is not None and check_idx < 6 and binary_pd_val > SHADOW_THRESHOLD:
                        shadow_flag = "⚠️ REVIEW REQUIRED"
                        rule_flags.append("SHADOW_MODEL_CONFLICT")
                     
            except Exception as e:
                _warn(f"Binary PD Shadow Model failed: {e}")

        # 🎯 NEW: Add investment zone classification
        investment_zone = self.INVESTMENT_ZONES.get(final_rating, 'UNKNOWN')
        zone_description = self.ZONE_DESCRIPTIONS.get(investment_zone, 'Unknown classification')
        investment_recommendation = self.INVESTMENT_RECOMMENDATIONS.get(investment_zone, 'No recommendation available')
        
        # Determine if investment grade (BBB or better)
        is_investment_grade = final_rating in ['AAA', 'AA', 'A', 'BBB']

        decision_trace = {
            "anchor": {
                "rating": anchor_rating,
                "confidence": anchor_conf,
            },
            "meta": {
                "goc": meta_rating_goc,
                "nang_cap": meta_rating_nc,
            },
            "logic": {
                "confidence_threshold": confidence_threshold,
                "coup": coup_triggered,
                "veto": veto_triggered,
                "risk_signal": effective_risk_signal,
                "ensemble_method": ensemble_method,
            },
            "probabilities": {
                "anchor": anchor_probs.tolist() if anchor_probs is not None else None,
                "meta_nc": rating_probs_meta.tolist() if rating_probs_meta is not None else None,
            },
            "rules": rule_flags,
            "flag": "COUP" if coup_triggered or (final_idx != anchor_idx) else "ANCHOR",
            "final_rating": final_rating,
        }

        return {
            "meta_features": meta,
            "specialists": {"L": p_L, "P": p_P, "CF": p_CF, "C": p_C},
            "rating_probs": anchor_probs,
            "predicted_rating": final_rating,
            "predicted_rating_index": final_idx,
            "pd": pd_score,
            "investment_zone": investment_zone,  # 🎯 NEW
            "zone_description": zone_description,  # 🎯 NEW
            "is_investment_grade": is_investment_grade,  # 🎯 NEW
            "investment_recommendation": investment_recommendation,  # 🎯 NEW
            "shadow_model": {
                "pd": binary_pd_val,
                "flag": shadow_flag
            },
            "core_engine_trace": decision_trace,
        }

    def _preprocess_features(
        self, raw_features: Sequence[float] | pd.Series | pd.DataFrame | Dict[str, Any]
    ) -> Tuple[pd.Series, np.ndarray, pd.DataFrame]:
        feature_order = self.feature_names if self.feature_names is not None else self.features_order
        series = _coerce_to_series(raw_features, self.features_order)
        series = self._normalize_percent_features(series)
        series = self._clip_extreme_features(series)
        scaled = self._prepare_input(series.reindex(self.features_order))
        df = pd.DataFrame([scaled], columns=self.features_order)
        if feature_order != self.features_order:
            df = df.rename(columns=dict(zip(self.features_order, feature_order)))
        return series, scaled, df[feature_order]

    def _normalize_percent_features(self, series: pd.Series) -> pd.Series:
        """Convert percent-based features from decimals (0-1) to percentages (0-100)."""
        return normalize_percent_series(series, self.percent_like_features)

    def _clip_extreme_features(self, series: pd.Series) -> pd.Series:
        adjusted = series.copy()
        adjusted["SIC Code"] = float(np.clip(adjusted.get("SIC Code", 0.0), 1000.0, 7000.0))
        if "ROE - Return On Equity" in adjusted:
            adjusted["ROE - Return On Equity"] = float(np.clip(adjusted["ROE - Return On Equity"], -50.0, 100.0))
        if "Return On Tangible Equity" in adjusted:
            adjusted["Return On Tangible Equity"] = float(np.clip(adjusted["Return On Tangible Equity"], -50.0, 150.0))
        return adjusted

    def _apply_extreme_rules(self, series: pd.Series, current_idx: int) -> Tuple[int, List[str]]:
        """Heuristic rules to catch extreme excellence/distress patterns."""
        flags: List[str] = []
        idx_map = {label: i for i, label in enumerate(self.rating_labels)}

        gm = series.get("Gross Margin", 0.0)
        op_margin = series.get("Operating Margin", 0.0)
        net_margin = series.get("Net Profit Margin", 0.0)
        debt_eq = series.get("Debt/Equity Ratio", 0.0)
        ltd_cap = series.get("Long-term Debt / Capital", 0.0)
        current_ratio = series.get("Current Ratio", 0.0)
        roe = series.get("ROE - Return On Equity", 0.0)

        # Distress caps
        if net_margin <= -5 and debt_eq >= 3:
            target = max(current_idx, idx_map.get("B", current_idx))
            if target != current_idx:
                current_idx = target
                flags.append("DISTRESS_CAP_B")

        if net_margin <= -15 and op_margin <= -5 and debt_eq >= 8:
            target = max(current_idx, idx_map.get("CCC/D", current_idx))
            if target != current_idx:
                current_idx = target
                flags.append("DISTRESS_CAP_CCC")

        # Excellence lifts
        if (
            gm >= 45
            and op_margin >= 20
            and debt_eq <= 0.5
            and ltd_cap <= 0.25
            and roe >= 20
            and current_ratio >= 2.0
        ):
            target = min(current_idx, idx_map.get("AA", current_idx))
            if target != current_idx:
                current_idx = target
                flags.append("EXCELLENT_CAP_AA")

        if (
            gm >= 55
            and op_margin >= 25
            and debt_eq <= 0.3
            and ltd_cap <= 0.2
            and roe >= 30
            and current_ratio >= 2.5
        ):
            target = min(current_idx, idx_map.get("AAA", current_idx))
            if target != current_idx:
                current_idx = target
                flags.append("EXCELLENT_CAP_AAA")

        return current_idx, flags


def _coerce_to_series(
    raw_features: Sequence[float] | pd.Series | pd.DataFrame | Dict[str, Any],
    features_order: List[str],
) -> pd.Series:
    """Map incoming raw inputs into a pandas Series with the canonical feature order."""
    if isinstance(raw_features, dict):
        from .feature_mapper import FeatureMapper

        mapped = FeatureMapper.map_features_dict(raw_features)
        filled = FeatureMapper.fill_missing_with_defaults(mapped)
        provided_count = len([k for k, v in mapped.items() if v not in (0.0, None) and k != "SIC Code"])
        total_count = len(features_order) - 1
        coverage = provided_count / total_count if total_count else 1.0
        if coverage < 0.5:
            warnings.warn(
                f"LOW DATA QUALITY: Only {provided_count}/{total_count} ({coverage:.0%}) features provided. "
                f"Prediction may be inaccurate due to extensive use of default values."
            )
        print(f"Mapped {provided_count} features to model format (coverage: {coverage:.0%})")
        raw_features = [filled.get(name, 0.0) for name in features_order]

    if isinstance(raw_features, pd.DataFrame):
        series = raw_features.iloc[0]
    elif isinstance(raw_features, pd.Series):
        series = raw_features
    else:
        series = pd.Series(raw_features, index=features_order)

    if len(series) != len(features_order):
        raise ValueError(f"Input must contain {len(features_order)} features. Got {len(series)}")

    return series.astype(float, copy=True)


def normalize_percent_series(series: pd.Series, percent_like_features) -> pd.Series:
    adjusted = series.copy()
    for name in percent_like_features:
        if name not in adjusted:
            continue
        val = adjusted.get(name)
        try:
            if pd.isna(val):
                continue
        except TypeError:
            continue
        if -1.5 <= val <= 1.5:
            adjusted[name] = val * 100.0
    return adjusted


def preprocess_quantitative_input(
    raw_features: Sequence[float] | pd.Series | pd.DataFrame | Dict[str, Any],
    scaler: Any | None = None,
    feature_names: List[str] | None = None,
    scaler_path: str | None = None,
    feature_names_path: str | None = None,
) -> Tuple[pd.Series, np.ndarray, pd.DataFrame]:
    """
    Public helper so other agents (UI, MAS_Core_Engine, etc.) can reuse the exact
    preprocessing pipeline used by QuantitativeRiskOrchestrator.
    Returns (series, scaled_array, dataframe_with_feature_names).
    """
    if scaler is None:
        if scaler_path is None:
            project_root = Path(__file__).resolve().parents[1]
            scaler_path = project_root / "Model" / "scaler.pkl"
        scaler = joblib.load(scaler_path)

    if feature_names is None and feature_names_path:
        feature_names = joblib.load(feature_names_path)

    features_order = QuantitativeRiskOrchestrator.features_order
    series = _coerce_to_series(raw_features, features_order)
    series = normalize_percent_series(series, QuantitativeRiskOrchestrator.percent_like_features)
    series = QuantitativeRiskOrchestrator._clip_extreme_features(QuantitativeRiskOrchestrator, series)  # type: ignore
    scaler_ready = series.reindex(features_order).values.reshape(1, -1)
    scaled = scaler.transform(scaler_ready).ravel()
    order = feature_names if feature_names is not None else features_order
    df = pd.DataFrame([scaled], columns=order)
    return series, scaled, df


class LLMBasedOrchestrator:
    def __init__(self, index_dir: str = None, company_db_dir: str = None):
        # RAG ENABLED - Real FAISS retrieval with Mistral generation
        # index_dir should point to pdf_index/ directory with FAISS index
        
        if index_dir is None:
            # Use default pdf_index directory
            default_index = Path(__file__).parent.parent / "pdf_index"
            if default_index.exists():
                index_dir = str(default_index)
                print(f"Using default RAG index: {index_dir}")
            else:
                print(f"[WARNING] No RAG index found. BRA agent is disabled, so this is OK. Expected: {default_index}")
                index_dir = None
        
        self.bra_agent = None
        self.gra_agent = None

        self.llm_model = "open-mistral-7b"  # Lightweight Mistral model for faster responses
        self.planning_system_prompt = "You are an expert Multi-Agent Orchestrator for qualitative credit risk analysis planning. Your only task is to generate a JSON plan based on the user's overall goal and available agent questions."
        self.summary_system_prompt = "You are an expert Multi-Agent Orchestrator for qualitative credit risk analysis synthesis. Your only task is to synthesize agent results into a comprehensive JSON report."
        print("[OK] LLMBasedOrchestrator initialized with real RAG retrieval + Mistral generation")

    def _normalize_questions(self, qobj):
        out = []
        if qobj is None:
            return out
        if isinstance(qobj, dict):
            for v in qobj.values():
                if isinstance(v, dict) and "question" in v:
                    out.append(v)
                elif isinstance(v, str):
                    out.append({"question": v, "purpose": ""})
                else:
                    out.append({"question": str(v), "purpose": ""})
            return out
        if isinstance(qobj, list):
            for v in qobj:
                if isinstance(v, dict) and "question" in v:
                    out.append(v)
                elif isinstance(v, str):
                    out.append({"question": v, "purpose": ""})
                else:
                    out.append({"question": str(v), "purpose": ""})
            return out
        return [{"question": str(qobj), "purpose": ""}]

    def _generate_plan(self, company_name: str, overall_goal: str) -> List[Dict[str, str]]:
        print(f"\n--- LLMBasedOrchestrator: Planning tasks for {company_name} to achieve goal: '{overall_goal}' ---")

        user_planning_prompt = LLM_ORCHESTRATOR_PLANNING_PROMPT_EN.format(
            company_name=company_name,
            overall_goal=overall_goal
        )

        # call_llm expects a single prompt string (and model/temperature kwargs).
        # pass the user planning prompt (system prompt is informational here).
        import time
        plan_str = call_llm(user_planning_prompt, model=self.llm_model, temperature=0.2)
        time.sleep(1.5)  # Rate limit protection

        try:
            plan_json_start = plan_str.find("```json")
            plan_json_end = plan_str.rfind("```")
            if plan_json_start >= 0 and plan_json_end > plan_json_start:
                json_part = plan_str[plan_json_start + len("```json"):plan_json_end].strip()
                plan = json.loads(json_part)
                print(f"--- LLMBasedOrchestrator: Generated plan: {json.dumps(plan, indent=2)}")
                return plan
            else:
                warnings.warn(f"Warning: Could not parse planning LLM output as clean JSON. Raw output: {plan_str[:500]}...")
                print("--- LLMBasedOrchestrator: Falling back to a default plan (first question for each agent).")
                default_plan = []
                return default_plan

        except json.JSONDecodeError as e:
            warnings.warn(f"Error decoding JSON plan from LLM: {e}. Raw output: {plan_str[:500]}...")
            print("--- LLMBasedOrchestrator: Falling back to a default plan due to JSON error.")
            default_plan = []
            return default_plan

    def _execute_plan(self, company_name: str, plan: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        print("\n--- LLMBasedOrchestrator: Executing plan ---")
        results = []
        for task in plan:
            # --- tolerant key lookup: accept 'agent' / 'Agent' / 'role' etc. ---
            agent_type = None
            if isinstance(task, dict):
                agent_type = task.get("agent") or task.get("Agent") or task.get("role") or task.get("Role")
                question = task.get("question") or task.get("Question") or task.get("task") or task.get("Task") or task.get("query") or task.get("prompt")
            else:
                # task might be a plain string in some fallback plans
                agent_type = None
                question = str(task)

            # normalize
            if isinstance(agent_type, str):
                agent_type = agent_type.strip().upper()

            if question is None:
                question = ""

            # If agent_type missing, default to BRA
            if not agent_type:
                agent_type = "BRA"

            print(f"  Executing {agent_type} Agent for question: '{str(question)[:80]}...'")

            try:
                if agent_type == "BRA":
                    result = {"error": "BRA agent is disabled", "analysis": "BRA functionality has been commented out. Only Shadow flag warnings are available."}
                elif agent_type == "GRA":
                    result = {"error": "GRA agent is disabled", "analysis": "GRA functionality has been removed."}
                else:
                    warnings.warn(f"Unknown agent type: {agent_type}. Defaulting to BRA.")
                    result = {"error": "BRA agent is disabled", "analysis": "BRA functionality has been commented out."}

                results.append({"agent": agent_type, "question": question, "result": result})
            except Exception as e:
                warnings.warn(f"Error executing {agent_type} Agent for question '{str(question)[:50]}...': {e}")
                results.append({"agent": agent_type, "question": question, "result": {"error": str(e)}})
        print("--- LLMBasedOrchestrator: Plan execution complete ---")
        return results

    def _synthesize_results(self, company_name: str, overall_goal: str, agent_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        print("\n--- LLMBasedOrchestrator: Synthesizing results ---")

        analysis_context_parts = []
        for res in agent_results:
            # tolerate different result shapes and missing keys
            if isinstance(res, dict):
                agent_type = res.get("agent") or res.get("Agent") or res.get("role") or "BRA"
                # Log when the original result dict did not contain an explicit 'agent' key
                if "agent" not in res:
                    try:
                        warnings.warn(f"Agent result missing 'agent' key; dumping result for debugging: {json.dumps(res, ensure_ascii=False)[:1000]}")
                    except Exception:
                        warnings.warn(f"Agent result missing 'agent' key; non-serializable result: {str(res)[:1000]}")
                question = res.get("question") or res.get("Question") or res.get("task") or ""
                result = res.get("result") or {}
            else:
                agent_type = "BRA"
                question = str(res)
                result = {}

            # Prefer 'analysis' then 'raw_llm_output' then stringified result
            analysis_text = None
            if isinstance(result, dict):
                analysis_text = result.get("analysis") or result.get("raw_llm_output")
            if not analysis_text:
                try:
                    analysis_text = json.dumps(result, ensure_ascii=False)
                except Exception:
                    analysis_text = str(result)

            analysis_context_parts.append(f"Agent: {agent_type}\nQuestion: {question}\nAnalysis:\n{analysis_text}\n---")
        analysis_context = "\n\n".join(analysis_context_parts)

        user_summary_prompt = LLM_ORCHESTRATOR_SUMMARY_PROMPT_EN.format(
            company_name=company_name,
            overall_goal=overall_goal,
            analysis_context=analysis_context
        )

        # pass user summary prompt to LLM call
        import time
        summary_str = call_llm(user_summary_prompt, model=self.llm_model, temperature=0.1)
        time.sleep(1.5)  # Rate limit protection

        try:
            summary_json_start = summary_str.find("```json")
            summary_json_end = summary_str.rfind("```")
            if summary_json_start >= 0 and summary_json_end > summary_json_start:
                json_part = summary_str[summary_json_start + len("```json"):summary_json_end].strip()
                summary_report = json.loads(json_part)
                print(f"--- LLMBasedOrchestrator: Synthesis complete. Summary: {json.dumps(summary_report, indent=2)}")
                return summary_report
            else:
                warnings.warn(f"Warning: Could not parse summary LLM output as clean JSON. Raw output: {summary_str[:500]}...")
                return {"error": "Failed to parse summary as JSON", "raw_output": summary_str}
        except json.JSONDecodeError as e:
            warnings.warn(f"Error decoding JSON summary from LLM: {e}. Raw output: {summary_str[:500]}...")
            return {"error": "Failed to decode JSON summary", "raw_output": summary_str}

    def run_analysis(self, company_name: str, overall_goal: str) -> Dict[str, Any]:
        print(f"\n===== Running LLM-Based Qualitative Analysis for {company_name} =====")

        plan = self._generate_plan(company_name, overall_goal)
        if not plan:
            return {"error": "Failed to generate a valid plan.", "company_name": company_name, "overall_goal": overall_goal}

        agent_results = self._execute_plan(company_name, plan)

        final_qualitative_report = self._synthesize_results(company_name, overall_goal, agent_results)

        print(f"\n===== LLM-Based Qualitative Analysis for {company_name} Completed =====")
        return {
            "overall_goal": overall_goal,
            "planning_result": plan,
            "agent_detailed_results": agent_results,
            "final_qualitative_report": final_qualitative_report,
        }


class ExecutiveAgent:
    def __init__(self, ml_model_paths: Dict[str, str], vector_db_dir: str):
        self.quantitative_orchestrator = QuantitativeRiskOrchestrator(model_paths=ml_model_paths)
        self.llm_orchestrator = LLMBasedOrchestrator(index_dir=vector_db_dir)
        self.llm_model = "open-mistral-7b"  # Lightweight Mistral model for faster responses
        self.system_prompt = "You are the ultimate Credit Rating Executive Agent. Your task is to combine quantitative and qualitative credit risk assessments into a comprehensive, final credit rating report."
        print("ExecutiveAgent initialized with QuantitativeRiskOrchestrator and LLMBasedOrchestrator.")

    def generate_full_credit_report(
        self,
        company_name: str,
        overall_goal: str,
        quantitative_features: Sequence[float] | pd.Series,
    ) -> Dict[str, Any]:
        print(f"\n===== Running Executive Agent for {company_name} =====")
        print(f"Overall Goal: '{overall_goal}'")

        # --- NEW: Accept dict-style JSON inputs and map them to model features ---
        if isinstance(quantitative_features, dict):
            # map the incoming dict (user keys) to the expected model feature order
            mapped = self._map_features(quantitative_features)
            # create a Series with proper index so QuantitativeRiskOrchestrator can reindex safely
            quantitative_features = pd.Series(mapped, index=self.quantitative_orchestrator.features_order)
        elif isinstance(quantitative_features, pd.DataFrame):
            quantitative_features = quantitative_features.iloc[0]

        print("\n--- Executive Agent: Running Quantitative Risk Analysis ---")
        quantitative_result = self.quantitative_orchestrator.evaluate(quantitative_features)
        print(f"Quantitative Analysis Result: Predicted Rating: {quantitative_result.get('predicted_rating')}, PD: {quantitative_result.get('pd')}")

        # Recursive conversion of numpy arrays to lists for JSON serialization
        def make_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: make_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_serializable(item) for item in obj]
            elif isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            else:
                return obj

        quantitative_result_serializable = make_serializable(quantitative_result)

        print("\n--- Executive Agent: Running LLM-Based Qualitative Analysis ---")
        # Temporarily skip LLM qualitative analysis to avoid rate limits
        # llm_based_analysis_output = self.llm_orchestrator.run_analysis(company_name, overall_goal)
        # final_qualitative_report = llm_based_analysis_output.get("final_qualitative_report", {})
        final_qualitative_report = {"qualitative_risk_outlook": "Skipped due to rate limits", "key_issues": [], "recommended_actions": ["Use quantitative results only"]}
        print(f"Qualitative Analysis Outlook: {final_qualitative_report.get('qualitative_risk_outlook', 'N/A')}")

        print("\n--- Executive Agent: Synthesizing Quantitative and Qualitative Findings ---")
        user_final_report_prompt = EXECUTIVE_AGENT_FINAL_REPORT_PROMPT_EN.format(
            company_name=company_name,
            overall_goal=overall_goal,
            quantitative_assessment_json=json.dumps(quantitative_result_serializable, indent=2, ensure_ascii=False),
            qualitative_assessment_json=json.dumps(final_qualitative_report, indent=2, ensure_ascii=False)
        )

        # call the LLM with the final report prompt
        import time
        final_report_str = call_llm(
            user_final_report_prompt,
            model=self.llm_model,
            temperature=0.1,
        )
        time.sleep(1.5)  # Rate limit protection

        try:
            final_json_start = final_report_str.find("```json")
            final_json_end = final_report_str.rfind("```")
            if final_json_start >= 0 and final_json_end > final_json_start:
                json_part = final_report_str[final_json_start + len("```json"):final_json_end].strip()
                final_report_json = json.loads(json_part)
                print(f"\n===== Executive Agent: Full Credit Report Generated for {company_name} =====")
                return final_report_json
            else:
                warnings.warn(f"Warning: Could not parse final report LLM output as clean JSON. Raw output: {final_report_str[:500]}...")
                return {"error": "Failed to parse final report as JSON", "raw_output": final_report_str}
        except json.JSONDecodeError as e:
            warnings.warn(f"Error decoding JSON final report from LLM: {e}. Raw output: {final_report_str[:500]}...")
            return {"error": "Failed to decode JSON final report", "raw_output": final_report_str}

    def _map_features(self, input_data: Dict[str, Any]) -> List[float]:
        """Map loose JSON keys from user input into the ordered feature list expected by the ML models.

        Returns a list of floats in the same order as `QuantitativeRiskOrchestrator.features_order`.
        Missing values are filled with 0.0.
        """
        # canonical mapping from common human-readable keys to internal feature names
        name_mapping = {
            "current ratio": "current_ratio",
            "current_ratio": "current_ratio",
            "currentratio": "current_ratio",
            "long-term debt / capital": "long_term_debt_over_capital",
            "long term debt over capital": "long_term_debt_over_capital",
            "long_term_debt_over_capital": "long_term_debt_over_capital",
            "debt/equity ratio": "debt_over_equity",
            "debt to equity": "debt_over_equity",
            "debt_over_equity": "debt_over_equity",
            "gross margin": "gross_margin",
            "gross_margin": "gross_margin",
            "operating margin": "operating_margin",
            "operating_margin": "operating_margin",
            "ebit margin": "ebit_margin",
            "ebit_margin": "ebit_margin",
            "ebitda margin": "ebitda_margin",
            "ebitda_margin": "ebitda_margin",
            "pre-tax profit margin": "pre_tax_profit_margin",
            "pre_tax_profit_margin": "pre_tax_profit_margin",
            "net profit margin": "net_profit_margin",
            "net_profit_margin": "net_profit_margin",
            "asset turnover": "asset_turnover",
            "asset_turnover": "asset_turnover",
            "roe": "roe",
            "roa": "roa",
            "roi": "roi",
            "operating cash flow per share": "operating_cf_per_share",
            "operating_cf_per_share": "operating_cf_per_share",
            "free cash flow per share": "free_cf_per_share",
            "free_cf_per_share": "free_cf_per_share",
            "sic code": "sic_code",
            "sic_code": "sic_code",
        }

        # normalize input keys: map lowercased keys (remove extra punctuation/spaces)
        normalized_input = {}
        for k, v in input_data.items():
            if not isinstance(k, str):
                key_norm = str(k).lower()
            else:
                key_norm = k.lower().strip()
            # collapse spaces and common punctuation for fuzzy compare
            key_compact = key_norm.replace(" ", "").replace("-", "").replace("/", "")
            normalized_input[key_norm] = v
            normalized_input[key_compact] = v
            # also include original lower form

        target_order = self.quantitative_orchestrator.features_order
        mapped_values: List[float] = []

        for feature_name in target_order:
            # try direct match first
            val = None
            # direct keys in input (possible user used internal name)
            if feature_name in input_data:
                val = input_data.get(feature_name)

            if val is None:
                # try normalized lookups
                for k, v in normalized_input.items():
                    mapped_to = name_mapping.get(k)
                    if mapped_to == feature_name:
                        val = v
                        break

            if val is None:
                # try fuzzy: compare compacted forms
                fname_compact = feature_name.replace("_", "")
                for k, v in normalized_input.items():
                    if k.replace(" ", "").replace("-", "").replace("/", "") == fname_compact:
                        val = v
                        break

            if val is None:
                # final fallback: 0.0
                warnings.warn(f"Missing feature '{feature_name}' in input JSON. Filling with 0.0.")
                val = 0.0

            try:
                mapped_values.append(float(val))
            except Exception:
                # if conversion fails, push 0.0 and warn
                warnings.warn(f"Could not convert value for feature '{feature_name}' to float: {val}. Using 0.0.")
                mapped_values.append(0.0)

        return mapped_values


def create_credit_rating_system(
    ml_model_paths: Dict[str, str] | None = None,
    vector_db_dir: str | None = None,
    scaler_path: str | None = None,
    meta_model_path: str | None = None,
    model_dir: str | None = None,
    default_csv_paths: List[str] | None = None,
) -> ExecutiveAgent:
    """Factory helper to construct an ExecutiveAgent with sane defaults.

    Parameters:
    - ml_model_paths: dict with keys 'L','P','CF','C' pointing to specialist model files.
    - vector_db_dir: path to vector DB / index directory used by agents.
    - scaler_path / meta_model_path: optional overrides for the quantitative orchestrator.

    Returns an initialized `ExecutiveAgent` instance.
    """
    # Backwards-compatible: accept model_dir argument from UI samples
    if model_dir is not None and ml_model_paths is None:
        model_root = Path(model_dir)
        ml_model_paths = {
            "L": str(model_root / "mas_agent_L.pkl"),
            "P": str(model_root / "mas_agent_P.pkl"),
            "CF": str(model_root / "mas_agent_CF.pkl"),
            "C": str(model_root / "mas_agent_C.pkl"),
        }

    if ml_model_paths is None:
        # try to autodiscover models in the project's Model folder
        project_root = Path(__file__).resolve().parents[1]
        model_root = project_root / "Model"
        ml_model_paths = {
            "L": str(model_root / "mas_agent_L.pkl"),
            "P": str(model_root / "mas_agent_P.pkl"),
            "CF": str(model_root / "mas_agent_CF.pkl"),
            "C": str(model_root / "mas_agent_C.pkl"),
        }

    if vector_db_dir is None:
        project_root = Path(__file__).resolve().parents[1]
        # Default to a temp_data directory so UI demos can use ephemeral data
        vector_db_dir = str(project_root / "temp_data" / "vector_db")

    # Ensure the vector DB / index directory exists so agents can initialize
    try:
        Path(vector_db_dir).mkdir(parents=True, exist_ok=True)
    except Exception:
        warnings.warn(f"Could not create index directory: {vector_db_dir}")

    # Prepare default documents so sidebar/UI does not need a manual upload step.
    try:
        project_root = Path(__file__).resolve().parents[1]
        default_docs_dir = project_root / "temp_data" / "default_docs"
        default_docs_dir.mkdir(parents=True, exist_ok=True)

        # Copy included S&P PDF into default docs (if present in workspace)
        try:
            src_pdf = project_root / "PDF" / "StandardAndPoors_Corporate_Ratings_Criteria.pdf"
            dst_pdf = default_docs_dir / src_pdf.name
            if src_pdf.exists() and not dst_pdf.exists():
                import shutil

                shutil.copy(str(src_pdf), str(dst_pdf))
        except Exception:
            warnings.warn("Failed to copy default PDF into temp_data/default_docs")

        # Create a small placeholder company profile text file
        try:
            company_txt = default_docs_dir / "default_company_profile.txt"
            if not company_txt.exists():
                company_txt.write_text(
                    "Company: Example Corp\nSummary: Placeholder company profile used as default RAG evidence.\n",
                    encoding="utf8",
                )
        except Exception:
            warnings.warn("Failed to create default company profile text file")

        # Try to build indexes for PDFs found in default_docs using rag_utils.ingest_pdf_to_faiss.
        try:
            from .rag_utils import ingest_pdf_to_faiss

            pdf_list = list(default_docs_dir.glob("*.pdf"))
            if pdf_list:
                # Ingest the first PDF directly into the root vector_db_dir so LLMBasedOrchestrator
                # can find an index at the directory it is pointed to (avoids "Index directory not found").
                first_pdf = pdf_list[0]
                try:
                    ingest_pdf_to_faiss(str(first_pdf), str(vector_db_dir))
                    print(f"[OK] Ingested {first_pdf.name} into vector DB: {vector_db_dir}")
                except Exception as e:
                    warnings.warn(f"Failed to ingest {first_pdf} into {vector_db_dir}: {e}")

                # Optionally ingest a second PDF into a subfolder (non-blocking)
                if len(pdf_list) > 1:
                    second_pdf = pdf_list[1]
                    out_sub = Path(vector_db_dir) / f"default_{second_pdf.stem}"
                    try:
                        ingest_pdf_to_faiss(str(second_pdf), str(out_sub))
                        print(f"[OK] Ingested {second_pdf.name} into sub-index: {out_sub}")
                    except Exception as e:
                        warnings.warn(f"Failed to ingest {second_pdf} into {out_sub}: {e}")
            else:
                warnings.warn("No PDFs found in default_docs to ingest.")
        except Exception:
            warnings.warn("RAG ingestion helper not available; default docs copied but not indexed.")
    except Exception:
        warnings.warn("Failed to prepare default docs for RAG ingestion.")

    # --- Load default CSVs (if any) and attach combined dataframe to the ExecutiveAgent ---
    combined_df = None
    try:
        if default_csv_paths:
            project_root = Path(__file__).resolve().parents[1]
            csv_frames = []
            for p in default_csv_paths:
                p_path = Path(p)
                if not p_path.is_absolute():
                    p_path = project_root / p_path
                try:
                    if p_path.exists():
                        df = pd.read_csv(p_path)
                        csv_frames.append(df)
                        print(f"Loaded CSV sample: {p_path}")
                    else:
                        print(f"Default CSV not found: {p_path}")
                except Exception as e:
                    print(f"Error loading CSV {p_path}: {e}")

            if csv_frames:
                try:
                    combined_df = pd.concat(csv_frames, ignore_index=True)
                    # save a copy for debugging / future use
                    tmp_dir = project_root / "temp_data"
                    tmp_dir.mkdir(parents=True, exist_ok=True)
                    combined_path = tmp_dir / "combined_financials.csv"
                    combined_df.to_csv(combined_path, index=False)
                    print(f"Combined CSV saved to {combined_path} ({len(combined_df)} rows)")
                except Exception as e:
                    print(f"Failed to combine/save CSVs: {e}")
            else:
                print("No default CSVs were loaded.")
    except Exception:
        warnings.warn("Failed while loading default CSVs.")

    exec_agent = ExecutiveAgent(ml_model_paths=ml_model_paths, vector_db_dir=vector_db_dir)

    # attach combined dataframe (if any) so callers or tests can access loaded data
    if combined_df is not None:
        try:
            setattr(exec_agent, "combined_financials", combined_df)
        except Exception:
            pass

    return exec_agent

