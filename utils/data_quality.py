"""
Data Quality Validation for Credit Rating
Enforces minimum data requirements for reliable analysis
"""

from typing import Dict, List, Tuple, Optional
import pandas as pd

class DataQualityValidator:
    """
    Validates input data meets minimum requirements for credit analysis
    Following banking best practices: require at least 1 of 3 key data types
    """
    
    REQUIRED_FEATURES = [
        'SIC Code',
        'Current Ratio',
        'Debt/Equity Ratio',
        'Net Profit Margin',
        'ROE - Return On Equity'
    ]
    
    @staticmethod
    def validate_financial_data(data: Dict) -> Tuple[bool, List[str], str]:
        """
        Validate financial data quality
        
        Returns:
            (is_valid, issues, quality_level)
            quality_level: 'excellent' | 'good' | 'minimal' | 'insufficient'
        """
        issues = []
        quality_score = 0
        
        # Check 1: Do we have basic required features?
        missing_required = []
        for feature in DataQualityValidator.REQUIRED_FEATURES:
            if feature not in data or data[feature] is None:
                missing_required.append(feature)
        
        if missing_required:
            issues.append(f"Missing critical features: {', '.join(missing_required)}")
        else:
            quality_score += 20
        
        # Check 2: Do we have historical data? (3-5 years)
        has_history = DataQualityValidator._check_historical_data(data)
        if has_history:
            quality_score += 30
            issues.append("✓ Has multi-year historical data")
        else:
            issues.append("⚠ Only current year data (single snapshot)")
        
        # Check 3: Do we have peer comparison data?
        has_peers = 'peer_data' in data or 'industry_benchmark' in data
        if has_peers:
            quality_score += 25
            issues.append("✓ Has peer/industry comparison data")
        else:
            issues.append("⚠ No peer comparison available")
        
        # Check 4: Do we have existing credit rating?
        has_rating = 'existing_rating' in data or 'agency_rating' in data
        if has_rating:
            quality_score += 25
            issues.append("✓ Has existing credit rating (strong anchor)")
        else:
            issues.append("⚠ No existing credit rating to calibrate against")
        
        # Determine quality level
        if quality_score >= 70:
            quality_level = 'excellent'
            is_valid = True
        elif quality_score >= 50:
            quality_level = 'good'
            is_valid = True
        elif quality_score >= 20:
            quality_level = 'minimal'
            is_valid = len(missing_required) == 0  # Valid only if no critical missing
        else:
            quality_level = 'insufficient'
            is_valid = False
        
        return is_valid, issues, quality_level
    
    @staticmethod
    def _check_historical_data(data: Dict) -> bool:
        """Check if data contains historical time series"""
        # Look for year-over-year data or time series indicators
        historical_keys = ['historical', 'history', 'years', 'trend', 'yoy']
        
        for key in data.keys():
            key_lower = key.lower()
            if any(hist_key in key_lower for hist_key in historical_keys):
                return True
        
        # Check if values are lists/arrays (indicating time series)
        for value in data.values():
            if isinstance(value, (list, tuple)) and len(value) >= 3:
                return True
        
        return False
    
    @staticmethod
    def generate_improvement_suggestions(issues: List[str], quality_level: str) -> str:
        """Generate actionable suggestions to improve data quality"""
        suggestions = []
        
        if quality_level == 'insufficient':
            suggestions.append("❌ **CRITICAL**: Cannot perform reliable credit analysis with current data.")
            suggestions.append("\n**Required Actions** (need at least 1):")
            suggestions.append("1. Upload full financial statements (3-5 years) - BEST option")
            suggestions.append("2. Provide list of peer companies (same industry) for comparison")
            suggestions.append("3. Provide existing credit rating from any agency (S&P, Moody's, Fitch, or bank rating)")
        
        elif quality_level == 'minimal':
            suggestions.append("⚠ **WARNING**: Analysis possible but reliability is LIMITED.")
            suggestions.append("\n**Strongly Recommended** (add at least 1):")
            suggestions.append("• Historical data (3-5 years) - significantly improves accuracy")
            suggestions.append("• Peer list for industry context")
            suggestions.append("• Existing rating as calibration anchor")
        
        elif quality_level == 'good':
            suggestions.append("✓ Data quality is GOOD for analysis.")
            suggestions.append("\n**Optional Enhancements**:")
            if "No peer comparison" in str(issues):
                suggestions.append("• Add peer data for more comprehensive industry context")
            if "Only current year" in str(issues):
                suggestions.append("• Add historical trends for better risk assessment")
        
        else:  # excellent
            suggestions.append("✅ **EXCELLENT** data quality - highly reliable analysis possible!")
        
        return "\n".join(suggestions)
    
    @staticmethod
    def check_minimum_requirements(data: Dict) -> Tuple[bool, str]:
        """
        Fast check: Do we meet ABSOLUTE minimum requirements?
        
        Returns:
            (can_proceed, error_message)
        """
        # Must have at least ONE of these:
        # 1. Full current year financials (>= 5 metrics)  # relaxed for interactive UI usage
        # 2. Historical data (any amount)
        # 3. Existing rating
        
        has_full_current = sum(1 for v in data.values() if v is not None) >= 5
        has_history = DataQualityValidator._check_historical_data(data)
        has_rating = 'existing_rating' in data or 'agency_rating' in data
        
        if has_full_current or has_history or has_rating:
            return True, ""
        
        error = (
            "❌ **Insufficient Data for Credit Analysis**\n\n"
            "Current data has too few metrics for reliable assessment.\n\n"
            "**Please provide at least ONE of the following:**\n"
            "1. Complete financial metrics (at least 10 indicators)\n"
            "2. Historical data (3-5 years)\n"
            "3. Existing credit rating from any agency\n\n"
            "💡 **Tip**: Upload full PDF financial reports or provide company ticker "
            "for automatic data retrieval."
        )
        
        return False, error
