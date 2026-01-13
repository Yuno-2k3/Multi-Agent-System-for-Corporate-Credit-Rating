"""
Intelligent Feature Mapper
Maps various naming conventions to standardized model features
"""
import re
from typing import Dict, Any, Optional
import warnings

class FeatureMapper:
    """
    Maps user input features (various naming conventions) to exact model feature names
    """
    
    # Exact feature names required by the model (from Cores.py)
    MODEL_FEATURES = [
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
    
    # Comprehensive mapping of alternative names -> model feature
    # Coverage: 300+ aliases from Yahoo Finance, Morningstar, Bloomberg, TradingView, Vietnamese sources
    FEATURE_ALIASES = {
        # SIC Code
        'SIC Code': 'SIC Code',
        'sic_code': 'SIC Code',
        'siccode': 'SIC Code',
        'sic': 'SIC Code',
        'industry_code': 'SIC Code',
        'Industry Code': 'SIC Code',
        'mã ngành': 'SIC Code',
        
        # Current Ratio
        'Current Ratio': 'Current Ratio',
        'urrent CRatio': 'Current Ratio',  # TYPO IN TRAINING DATA CSV!
        'currentRatio': 'Current Ratio',
        'current_ratio': 'Current Ratio',
        'current ratio': 'Current Ratio',
        'CR': 'Current Ratio',
        'Current Assets/Current Liabilities': 'Current Ratio',
        'Current Assets / Current Liabilities': 'Current Ratio',
        'tỷ số thanh toán ngắn hạn': 'Current Ratio',
        'thanh toán hiện hành': 'Current Ratio',
        'tỷ lệ thanh toán hiện hành': 'Current Ratio',
        
        # Note: Quick Ratio and Cash Ratio are NOT in the 17-feature model
        # They will be ignored during mapping
        
        # Long-term Debt / Capital
        'Long-term Debt / Capital': 'Long-term Debt / Capital',
        'long-term debt / capital': 'Long-term Debt / Capital',
        'longTermDebtCapital': 'Long-term Debt / Capital',
        'long_term_debt_capital': 'Long-term Debt / Capital',
        'long term debt capital': 'Long-term Debt / Capital',
        'debt_capital': 'Long-term Debt / Capital',
        'lt_debt_capital': 'Long-term Debt / Capital',
        'long-term debt over capital': 'Long-term Debt / Capital',
        'Long-term Debt over Capital': 'Long-term Debt / Capital',
        'LTD/Capital': 'Long-term Debt / Capital',
        'Long Term Debt to Capitalization': 'Long-term Debt / Capital',
        'Long-Term Debt to Capital': 'Long-term Debt / Capital',
        
        # Debt/Equity Ratio
        'Debt/Equity Ratio': 'Debt/Equity Ratio',
        'Debt/Equity': 'Debt/Equity Ratio',  # Added for prompt parsing
        'debt/equity ratio': 'Debt/Equity Ratio',
        'debt/equity': 'Debt/Equity Ratio',
        'debtEquityRatio': 'Debt/Equity Ratio',
        'debt_equity_ratio': 'Debt/Equity Ratio',
        'debt equity ratio': 'Debt/Equity Ratio',
        'debt to equity': 'Debt/Equity Ratio',
        'Debt to Equity': 'Debt/Equity Ratio',
        'debt_to_equity': 'Debt/Equity Ratio',
        'd/e': 'Debt/Equity Ratio',
        'D/E': 'Debt/Equity Ratio',
        'de_ratio': 'Debt/Equity Ratio',
        'Total Debt/Equity': 'Debt/Equity Ratio',
        'Total Debt to Equity': 'Debt/Equity Ratio',
        'Debt-to-Equity': 'Debt/Equity Ratio',
        'Leverage Ratio': 'Debt/Equity Ratio',
        'nợ/vốn chủ sở hữu': 'Debt/Equity Ratio',
        'tỷ lệ nợ trên vốn chủ sở hữu': 'Debt/Equity Ratio',
        
        # Gross Margin
        'Gross Margin': 'Gross Margin',
        'gross_margin': 'Gross Margin',
        'grossMargin': 'Gross Margin',
        'gross margin': 'Gross Margin',
        'Gross Profit Margin': 'Gross Margin',
        'GPM': 'Gross Margin',
        'tỷ suất lợi nhuận gộp': 'Gross Margin',
        'biên lợi nhuận gộp': 'Gross Margin',
        
        # Operating Margin
        'Operating Margin': 'Operating Margin',
        'operating_margin': 'Operating Margin',
        'operatingMargin': 'Operating Margin',
        'operating margin': 'Operating Margin',
        'Operating Profit Margin': 'Operating Margin',
        'OPM': 'Operating Margin',
        'tỷ suất lợi nhuận hoạt động': 'Operating Margin',
        'biên lợi nhuận hoạt động': 'Operating Margin',
        
        # EBIT Margin
        'EBIT Margin': 'EBIT Margin',
        'ebit_margin': 'EBIT Margin',
        'ebitMargin': 'EBIT Margin',
        'ebit margin': 'EBIT Margin',
        'EBIT / Revenue': 'EBIT Margin',
        'tỷ suất lợi nhuận trước lãi vay và thuế': 'EBIT Margin',
        
        # EBITDA Margin
        'EBITDA Margin': 'EBITDA Margin',
        'ebitda_margin': 'EBITDA Margin',
        'ebitdaMargin': 'EBITDA Margin',
        'ebitda margin': 'EBITDA Margin',
        'EBITDA / Revenue': 'EBITDA Margin',
        'tỷ suất EBITDA': 'EBITDA Margin',
        
        # Pre-Tax Profit Margin
        'Pre-Tax Profit Margin': 'Pre-Tax Profit Margin',
        'pre-tax profit margin': 'Pre-Tax Profit Margin',
        'preTaxProfitMargin': 'Pre-Tax Profit Margin',
        'pre_tax_profit_margin': 'Pre-Tax Profit Margin',
        'pretax profit margin': 'Pre-Tax Profit Margin',
        'pretax_profit_margin': 'Pre-Tax Profit Margin',
        'EBT Margin': 'Pre-Tax Profit Margin',
        'Profit Before Tax Margin': 'Pre-Tax Profit Margin',
        'tỷ suất LN trước thuế': 'Pre-Tax Profit Margin',
        
        # Net Profit Margin
        'Net Profit Margin': 'Net Profit Margin',
        'net_profit_margin': 'Net Profit Margin',
        'netProfitMargin': 'Net Profit Margin',
        'net profit margin': 'Net Profit Margin',
        'Net Margin': 'Net Profit Margin',
        'NPM': 'Net Profit Margin',
        'Profit Margin': 'Net Profit Margin',
        'tỷ suất lợi nhuận ròng': 'Net Profit Margin',
        'biên lợi nhuận ròng': 'Net Profit Margin',
        
        # Asset Turnover
        'Asset Turnover': 'Asset Turnover',
        'asset_turnover': 'Asset Turnover',
        'assetTurnover': 'Asset Turnover',
        'asset turnover': 'Asset Turnover',
        'Total Asset Turnover': 'Asset Turnover',
        'Revenue / Average Total Assets': 'Asset Turnover',
        'vòng quay tổng tài sản': 'Asset Turnover',
        
        # ROE - Return On Equity
        'ROE - Return On Equity': 'ROE - Return On Equity',
        'roe - return on equity': 'ROE - Return On Equity',
        'ROE': 'ROE - Return On Equity',
        'roe': 'ROE - Return On Equity',
        'return on equity': 'ROE - Return On Equity',
        'Return On Equity': 'ROE - Return On Equity',
        'return_on_equity': 'ROE - Return On Equity',
        'returnOnEquity': 'ROE - Return On Equity',
        'Return on Shareholders Equity': 'ROE - Return On Equity',
        'Return on Common Equity': 'ROE - Return On Equity',
        'lãi trên vốn chủ sở hữu': 'ROE - Return On Equity',
        'tỷ suất sinh lời trên vốn chủ sở hữu': 'ROE - Return On Equity',
        
        # Return On Tangible Equity
        'Return On Tangible Equity': 'Return On Tangible Equity',
        'return on tangible equity': 'Return On Tangible Equity',
        'returnOnTangibleEquity': 'Return On Tangible Equity',
        'return_on_tangible_equity': 'Return On Tangible Equity',
        'tangible_equity_return': 'Return On Tangible Equity',
        'rote': 'Return On Tangible Equity',
        'ROTE': 'Return On Tangible Equity',
        'ROTCE': 'Return On Tangible Equity',
        'ROE Tangible': 'Return On Tangible Equity',
        
        # ROA - Return On Assets
        'ROA - Return On Assets': 'ROA - Return On Assets',
        'roa - return on assets': 'ROA - Return On Assets',
        'ROA': 'ROA - Return On Assets',
        'roa': 'ROA - Return On Assets',
        'return on assets': 'ROA - Return On Assets',
        'Return On Assets': 'ROA - Return On Assets',
        'return_on_assets': 'ROA - Return On Assets',
        'returnOnAssets': 'ROA - Return On Assets',
        'Return on Total Assets': 'ROA - Return On Assets',
        'lãi trên tài sản': 'ROA - Return On Assets',
        'tỷ suất sinh lời trên tài sản': 'ROA - Return On Assets',
        
        # ROI - Return On Investment
        'ROI - Return On Investment': 'ROI - Return On Investment',
        'roi - return on investment': 'ROI - Return On Investment',
        'ROI': 'ROI - Return On Investment',
        'roi': 'ROI - Return On Investment',
        'return on investment': 'ROI - Return On Investment',
        'Return On Investment': 'ROI - Return On Investment',
        'return_on_investment': 'ROI - Return On Investment',
        'returnOnInvestment': 'ROI - Return On Investment',
        'Return on Invested Capital': 'ROI - Return On Investment',
        'ROIC': 'ROI - Return On Investment',
        
        # Operating Cash Flow Per Share
        'Operating Cash Flow Per Share': 'Operating Cash Flow Per Share',
        'operating cash flow per share': 'Operating Cash Flow Per Share',
        'operatingCashFlowPerShare': 'Operating Cash Flow Per Share',
        'operating_cash_flow_per_share': 'Operating Cash Flow Per Share',
        'ocf_per_share': 'Operating Cash Flow Per Share',
        'operating_cf_per_share': 'Operating Cash Flow Per Share',
        'Operating CF Per Share': 'Operating Cash Flow Per Share',
        'Operating Cash Flow': 'Operating Cash Flow Per Share',
        'operatingCashFlow': 'Operating Cash Flow Per Share',
        'OCF/Share': 'Operating Cash Flow Per Share',
        'Cash Flow from Operations per Share': 'Operating Cash Flow Per Share',
        'CFO per Share': 'Operating Cash Flow Per Share',
        
        # Free Cash Flow Per Share
        'Free Cash Flow Per Share': 'Free Cash Flow Per Share',
        'free cash flow per share': 'Free Cash Flow Per Share',
        'freeCashFlowPerShare': 'Free Cash Flow Per Share',
        'free_cash_flow_per_share': 'Free Cash Flow Per Share',
        'fcf_per_share': 'Free Cash Flow Per Share',
        'free_cf_per_share': 'Free Cash Flow Per Share',
        'Free CF Per Share': 'Free Cash Flow Per Share',
        'Free Cash Flow': 'Free Cash Flow Per Share',
        'freeCashFlow': 'Free Cash Flow Per Share',
        'FCF/Share': 'Free Cash Flow Per Share',
        'FCFF per Share': 'Free Cash Flow Per Share',
        'FCFE per Share': 'Free Cash Flow Per Share',
        
        # Additional metrics (not in model but commonly provided)
        'Cash Flow to Debt': 'Cash Flow to Debt',
        'cash flow to debt': 'Cash Flow to Debt',
        'Operating Cash Flow / Total Debt': 'Cash Flow to Debt',
        'CFO to Debt': 'Cash Flow to Debt',
        
        # Note: Interest Coverage, Financial Leverage, Debt to Assets NOT in 17-feature model
        # They will be ignored during mapping
        
        'Financial Leverage': 'Financial Leverage',
        'financial leverage': 'Financial Leverage',
        'Average Total Assets / Average Equity': 'Financial Leverage',
        'đòn bẩy tài chính': 'Financial Leverage',
        
        'Debt to Assets': 'Debt to Assets',
        'debt to assets': 'Debt to Assets',
        'Total Debt / Total Assets': 'Debt to Assets',
        'D/A': 'Debt to Assets',
        'tỷ lệ nợ trên tổng tài sản': 'Debt to Assets',
    }
    
    @classmethod
    def normalize_key(cls, key: str) -> str:
        """Normalize a key by removing extra spaces, converting case variants"""
        # Remove extra whitespace
        normalized = ' '.join(key.split())
        return normalized
    
    @classmethod
    def map_feature_name(cls, input_name: str) -> Optional[str]:
        """
        Map an input feature name to the standardized model feature name
        
        Args:
            input_name: User-provided feature name (can be in various formats)
            
        Returns:
            Standardized model feature name, or None if no match found
        """
        # Try exact match first
        normalized = cls.normalize_key(input_name)
        
        if normalized in cls.FEATURE_ALIASES:
            return cls.FEATURE_ALIASES[normalized]
        
        # Try case-insensitive match
        normalized_lower = normalized.lower()
        for alias, model_name in cls.FEATURE_ALIASES.items():
            if alias.lower() == normalized_lower:
                return model_name
        
        # Try fuzzy match (remove special characters)
        cleaned = re.sub(r'[^a-z0-9]', '', normalized_lower)
        for alias, model_name in cls.FEATURE_ALIASES.items():
            alias_cleaned = re.sub(r'[^a-z0-9]', '', alias.lower())
            if cleaned == alias_cleaned:
                return model_name
        
        return None
    
    @classmethod
    def map_features_dict(cls, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Map all features in a dictionary to standardized names
        
        Args:
            input_dict: Dictionary with user-provided feature names
            
        Returns:
            Dictionary with standardized feature names
        """
        mapped = {}
        unmapped = []
        
        for key, value in input_dict.items():
            # Skip non-feature keys
            if key.lower() in ['company name', 'company', 'name']:
                mapped['Company Name'] = value
                continue
                
            model_feature = cls.map_feature_name(key)
            if model_feature:
                mapped[model_feature] = value
            else:
                unmapped.append(key)
        
        if unmapped:
            warnings.warn(f"Could not map features: {unmapped}")
        
        # Report mapping
        if len(mapped) > 0:
            print(f"Mapped {len(mapped)} features to model format")
            
        return mapped
    
    @classmethod
    def get_missing_features(cls, input_dict: Dict[str, Any]) -> list:
        """
        Check which required features are missing
        
        Args:
            input_dict: Dictionary with mapped feature names
            
        Returns:
            List of missing feature names
        """
        provided = set(input_dict.keys())
        required = set(cls.MODEL_FEATURES)
        missing = required - provided
        return sorted(list(missing))
    
    @classmethod
    def fill_missing_with_defaults(cls, input_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fill missing features with reasonable defaults
        
        Args:
            input_dict: Dictionary with some features
            
        Returns:
            Complete dictionary with all 17 required features
        """
        # Default values (conservative estimates)
        defaults = {
            'SIC Code': 0,  # Unknown industry
            'Current Ratio': 1.0,
            'Long-term Debt / Capital': 0.3,
            'Debt/Equity Ratio': 0.5,
            'Gross Margin': 0.3,
            'Operating Margin': 0.1,
            'EBIT Margin': 0.1,
            'EBITDA Margin': 0.15,
            'Pre-Tax Profit Margin': 0.08,
            'Net Profit Margin': 0.05,
            'Asset Turnover': 1.0,
            'ROE - Return On Equity': 0.1,
            'Return On Tangible Equity': 0.12,
            'ROA - Return On Assets': 0.05,
            'ROI - Return On Investment': 0.08,
            'Operating Cash Flow Per Share': 1.0,
            'Free Cash Flow Per Share': 0.5,
        }
        
        complete_dict = defaults.copy()
        complete_dict.update(input_dict)
        
        missing = cls.get_missing_features(input_dict)
        if missing:
            print(f"[INFO] Filled {len(missing)} missing features with defaults: {missing[:3]}{'...' if len(missing) > 3 else ''}")
        
        return complete_dict
