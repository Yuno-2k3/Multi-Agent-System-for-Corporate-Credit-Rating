import re

def extract_company_name(text):
    """Extract company name from text using multiple patterns (Enhanced)"""
    financial_terms = {'current', 'ratio', 'quick', 'debt', 'equity', 'interest', 'coverage', 
                     'roe', 'roa', 'net', 'profit', 'margin', 'gross', 'operating', 'ebitda',
                     'asset', 'turnover', 'inventory', 'receivables', 'total', 'long', 'term',
                     'cash', 'flow', 'revenue', 'sic', 'code', 'this', 'that', 'the', 'a', 'an', 'it',
                     'predict', 'assess', 'analyze', 'rate', 'for', 'based', 'on', 'with', 'using', 'given',
                     'credit', 'rating'}  # Added 'credit' and 'rating' to filter out
    
    # Pattern 1: Explicit "Company name is..."
    match = re.search(r'(?:name of the company|company name)\s+is\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+)(?=[,.;?!]|$)', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        return name

    # Pattern 1.5: Specific "Predict credit rating for [Name]"
    match = re.search(r'predict\s+credit\s+rating\s+for\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?=[,.;?!]|$)', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        return name
    
    # Pattern 1.6: "Predict credit [Name]" (without "rating for")
    match = re.search(r'predict\s+credit\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?=[,.;?!]|$)', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        # Remove "rating" if accidentally captured
        name = re.sub(r'^rating\s+', '', name, flags=re.IGNORECASE)
        if len(name) > 2 and name.lower() not in financial_terms:
            return name.strip()

    # Pattern 2: Action verbs + "for" (e.g., "Predict for Retailchain Inc...")
    match = re.search(r'\b(?:for|rate|analyze|predict|assess|check|review|evaluate|report|score)\s+(?:for\s+)?([A-Z][a-zA-Z0-9\s&.\'\-\(\)]+?)(?:(?:\s+(?:with|using|based|given|Current|Quick|Debt|ROE|Interest|EBITDA|Margin|Revenue|Profit|SIC|and|,|\.|:|in\s+Q|on\s+\d|FY|Quarter|status|performance))|:|$)', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        # Clean up trailing words
        name = re.sub(r'\s+(?:based|with|using|given|and|in|on|status|performance)$', '', name, flags=re.IGNORECASE)
        # Remove "credit rating for" or "credit" prefix
        name = re.sub(r'^credit\s+rating\s+for\s+', '', name, flags=re.IGNORECASE)
        name = re.sub(r'^credit\s+', '', name, flags=re.IGNORECASE)
        
        if len(name) > 2 and name.lower() not in financial_terms and name.split()[0].lower() not in financial_terms:
            return name.strip()

    # Pattern 3: "Company [Name]..."
    match = re.search(r'company\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?:\s+(?:with|having|is|Current|Quick|Debt|ROE|$|[.,?!]))', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        if name.lower() not in financial_terms and name.split()[0].lower() not in financial_terms:
            return name

    # Pattern 4: "Rating of/for [Name]..."
    match = re.search(r'rating\s+(?:of|for)\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?:\s+(?:in|on|at|with|$))', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Pattern 5: "What is the rating for [Name]..."
    match = re.search(r'what\s+is\s+(?:the\s+)?(?:credit\s+)?rating\s+for\s+([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?:\s+(?:in|on|at|with|\?|$))', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Pattern 5.5: "Export PDF [Name]"
    match = re.search(r'(?:export|download|generate|xuất|tạo)\s+(?:pdf|report|file|báo cáo)\s+(?:for\s+)?([A-Z0-9][a-zA-Z0-9\s&.\'\-]+?)(?=[,.;?!]|$)', text, re.IGNORECASE)
    if match:
        name = match.group(1).strip()
        if name.lower() not in ["pdf", "report", "file", "báo cáo", "chart", "metrics"]:
             return name

    match = re.search(r'\b((?!(?:Analyze|Rate|Evaluate|Predict|Assess|Show|Visualise|Visualize|Please)\b)[A-Z0-9][a-zA-Z0-9\s&.\'\-]+\s+(?:Inc\.?|Corp\.?|Ltd\.?|LLC|GmbH|S\.A\.|PLC|Group|Holdings))\b', text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    return None

    return None

def extract_financial_data_from_text(text: str) -> dict:
    """
    Extract financial key-value pairs from text.
    Handles formats:
    - Key: Value (newline or comma separated)
    - Key = Value
    - Key - Value
    """
    data = {}
    
    # Pre-processing: Replace common separators with newlines for easier regex
    # But keep commas if they are part of numbers (e.g. 1,000) - tricky?
    # Actually, simpler to regex for "Key: Value" patterns directly.
    
    # Regex for "Key: Value" or "Key=Value"
    # Captures: (Key) (:|=) (Value)
    # Value can be a number (int/float)
    
    # Financial keys often contain spaces, so likely [A-Za-z /-]+
    pattern = re.compile(r'([A-Za-z0-9 /\-\(\)]+?)\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+)', re.MULTILINE)
    
    matches = pattern.findall(text)
    for key, val in matches:
        clean_key = key.strip()
        # Filter out common noise words if caught as keys
        if len(clean_key) < 2 or clean_key.lower() in {"company", "inc", "predict", "analyze"}:
            continue
            
        try:
            data[clean_key] = float(val)
        except:
            pass
            
    return data

def extract_multiple_company_names(text: str) -> list:
    """
    Extract multiple company names for comparison logic.
    Supports formats:
    - Compare A vs B
    - Compare A and B
    - Compare A, B, and C
    """
    # Remove "Compare" or "vs" keywords to isolate names
    text_clean = text.lower()
    for kw in ["compare", "assess", "versus", "vs."]:
        text_clean = text_clean.replace(kw, "")
    
    # Split by common separators
    parts = re.split(r'\s+(?:vs|and|with|,)\s+', text, flags=re.IGNORECASE)
    
    companies = []
    # Reuse single extraction logic or simple cleaning
    for part in parts:
        clean = part.strip()
        # Remove "Compare" prefix if still attached to first element
        clean = re.sub(r'^(?:compare|versus|vs\.?)\s+', '', clean, flags=re.IGNORECASE)
        
        if len(clean) > 2 and clean.lower() not in ["compare", "company", "companies"]:
             companies.append(clean)
             
    # De-duplicate preserving order
    seen = set()
    result = []
    for c in companies:
        if c.lower() not in seen:
            seen.add(c.lower())
            result.append(c)
            
    return result
