
from typing import Dict, Any, Tuple, Optional


def apply_hard_overrides(features: Dict[str, float]) -> Tuple[Optional[str], str]:

    # Extract features with safe defaults
    roe = features.get("ROE - Return On Equity", 0.0)
    roa = features.get("ROA - Return On Assets", 0.0)
    de = features.get("Debt/Equity Ratio", 999.0)
    cr = features.get("Current Ratio", 1.0)
    npm = features.get("Net Profit Margin", 0.0)
    gm = features.get("Gross Margin", 0.0)
    ebitda_m = features.get("EBITDA Margin", 0.0)
    
    # Convert percentages to decimals if needed (user might input as 0-100)
    if abs(roe) > 2.0:  # Likely in percentage form
        roe /= 100.0
    if abs(roa) > 2.0:
        roa /= 100.0
    if abs(npm) > 2.0:
        npm /= 100.0
    if abs(gm) > 2.0:
        gm /= 100.0
    # CCC/D rule removed in favor of Binary PD Shadow Model
    # if de > 4.0:
    #     return "CCC/D", f"🔴 CRITICAL: Extreme leverage (D/E={de:.1f})"
    
    # ========================================================================
    # PRIORITY 2: AAA - FORTRESS BALANCE SHEET (4/7 criteria)
    # ========================================================================
    aaa_criteria = [
        roe > 0.35,      # 35%+ ROE
        roa > 0.20,      # 20%+ ROA
        de < 0.25,       # D/E < 0.25
        cr > 3.0,        # CR > 3.0
        gm > 0.35,       # 35%+ Gross Margin
        ebitda_m > 0.30, # 30%+ EBITDA Margin
        npm > 0.20       # 20%+ Net Margin
    ]
    aaa_count = sum(aaa_criteria)
    
    if aaa_count >= 5:
        return "AAA", f"⭐ FORTRESS: {aaa_count}/7 elite criteria met (ROE={roe:.1%}, D/E={de:.2f})"
    
    # ========================================================================
    # NO OVERRIDE - Let ML models decide
    # ========================================================================
    return None, "No expert rule triggered - ML ensemble will decide"


def validate_override_logic(test_cases: Dict[str, Dict[str, float]]) -> None:
    """
    Test harness to validate override rules against known cases.
    Run this before deploying to production.
    """
    print("\n" + "="*80)
    print("🧪 TESTING EXPERT OVERRIDE RULES")
    print("="*80)
    
    for case_name, features in test_cases.items():
        rating, reason = apply_hard_overrides(features)
        
        if rating:
            print(f"\n✅ {case_name}")
            print(f"   Override: {rating}")
            print(f"   Reason: {reason}")
        else:
            print(f"\n⚪ {case_name}")
            print(f"   No override - ML model will predict")
    
    print("\n" + "="*80)


