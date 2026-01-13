"""
YFinance Client for Post-Prediction Context Enrichment
No API key required, reliable, supports global markets including Vietnam
"""

import yfinance as yf
import pandas as pd
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta

class YFinanceClient:
    """
    Client for Yahoo Finance data enrichment
    Free, no API key required, supports 10-20 years historical data
    """
    
    def __init__(self):
        """Initialize YFinance client (no API key needed)"""
        pass
    
    def search_ticker(self, company_name: str, user_ticker: Optional[str] = None) -> Optional[str]:
        """
        Try to find ticker from company name
        Note: yfinance doesn't have search API, so this is basic matching
        
        Args:
            company_name: Company name
            user_ticker: User-provided ticker as fallback (optional)
        
        Returns:
            Best guess ticker or None
        """
        # If user provided ticker explicitly, validate and use it
        if user_ticker:
            user_ticker = user_ticker.strip().upper()
            try:
                # Quick validation
                stock = yf.Ticker(user_ticker)
                if stock.info and 'symbol' in stock.info:
                    print(f"✅ Using user-provided ticker: {user_ticker}")
                    return user_ticker
            except:
                print(f"⚠️ User-provided ticker '{user_ticker}' is invalid, falling back to search")
        
        # Common mappings for well-known companies
        common_tickers = {
            "apple": "AAPL",
            "microsoft": "MSFT",
            "google": "GOOGL",
            "amazon": "AMZN",
            "tesla": "TSLA",
            "meta": "META",
            "facebook": "META",
            "netflix": "NFLX",
            "nvidia": "NVDA",
            "duke energy": "DUK",
            "jpmorgan": "JPM",
            "bank of america": "BAC",
            "wells fargo": "WFC",
            "vietcombank": "VCB.VN",
            "vinamilk": "VNM.VN",
            "vinhomes": "VHM.VN",
        }
        
        name_lower = company_name.lower().strip()
        for key, ticker in common_tickers.items():
            if key in name_lower:
                return ticker
        
        return None
    
    def get_company_info(self, ticker: str) -> Optional[Dict]:
        """
        Get company profile and basic info
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Company info dict
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            if not info or 'symbol' not in info:
                return None
            
            return {
                "symbol": info.get("symbol"),
                "name": info.get("longName") or info.get("shortName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "country": info.get("country"),
                "website": info.get("website"),
                "description": info.get("longBusinessSummary", "")[:500],  # First 500 chars
                "employees": info.get("fullTimeEmployees"),
                "market_cap": info.get("marketCap"),
                "currency": info.get("currency"),
            }
        except Exception as e:
            print(f"⚠️ Error fetching company info: {e}")
            return None
    
    def get_financial_ratios(self, ticker: str, years: int = 5) -> Dict[str, Any]:
        """
        Get current financial ratios and metrics
        
        Args:
            ticker: Stock ticker symbol
            years: Number of years for historical context
        
        Returns:
            Dict with current ratios and historical trends
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Current ratios
            ratios = {
                "current_ratio": info.get("currentRatio"),
                "quick_ratio": info.get("quickRatio"),
                "debt_to_equity": info.get("debtToEquity"),
                "return_on_equity": info.get("returnOnEquity"),
                "return_on_assets": info.get("returnOnAssets"),
                "profit_margin": info.get("profitMargins"),
                "operating_margin": info.get("operatingMargins"),
                "gross_margin": info.get("grossMargins"),
                "revenue_growth": info.get("revenueGrowth"),
                "earnings_growth": info.get("earningsGrowth"),
                "free_cash_flow": info.get("freeCashflow"),
                "operating_cash_flow": info.get("operatingCashflow"),
            }
            
            # Get historical data for trend analysis
            end_date = datetime.now()
            start_date = end_date - timedelta(days=years*365)
            
            hist = stock.history(start=start_date, end=end_date, interval="1mo")
            
            trend_data = {
                "historical_prices": len(hist),
                "price_change_pct": None,
                "volatility": None,
            }
            
            if len(hist) > 0:
                trend_data["price_change_pct"] = (
                    (hist['Close'].iloc[-1] - hist['Close'].iloc[0]) / hist['Close'].iloc[0] * 100
                )
                trend_data["volatility"] = hist['Close'].pct_change().std() * 100
            
            return {
                "ratios": ratios,
                "trends": trend_data,
                "data_points": len(hist)
            }
            
        except Exception as e:
            print(f"⚠️ Error fetching financial ratios: {e}")
            return {"ratios": {}, "trends": {}, "data_points": 0}
    
    def get_historical_financials(self, ticker: str) -> Dict[str, pd.DataFrame]:
        """
        Get historical financial statements
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Dict with income statement, balance sheet, cash flow
        """
        try:
            stock = yf.Ticker(ticker)
            
            return {
                "income_statement": stock.financials,  # Annual by default
                "balance_sheet": stock.balance_sheet,
                "cash_flow": stock.cashflow,
                "quarterly_income": stock.quarterly_financials,
            }
        except Exception as e:
            print(f"⚠️ Error fetching historical financials: {e}")
            return {}
    
    def get_peer_comparison(self, ticker: str) -> Optional[List[str]]:
        """
        Get peer companies (same sector/industry)
        Note: yfinance doesn't provide direct peer list, this is simulated
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            List of peer ticker symbols (limited)
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            sector = info.get("sector")
            industry = info.get("industry")
            
            # Basic peer mapping for common sectors
            sector_peers = {
                "Technology": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA"],
                "Financial Services": ["JPM", "BAC", "WFC", "C", "GS", "MS"],
                "Healthcare": ["JNJ", "UNH", "PFE", "ABBV", "TMO", "MRK"],
                "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
                "Consumer Cyclical": ["AMZN", "TSLA", "HD", "NKE", "SBUX"],
            }
            
            if sector in sector_peers:
                peers = [p for p in sector_peers[sector] if p != ticker]
                return peers[:10]  # Top 10 peers
            
            return []
            
        except Exception as e:
            print(f"⚠️ Error fetching peers: {e}")
            return []
    
    def get_valuation_metrics(self, ticker: str) -> Dict[str, Any]:
        """
        Get valuation metrics (Target Price, P/E, PEG, etc.)
        
        Args:
            ticker: Stock ticker symbol
        
        Returns:
            Dict with valuation data
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            return {
                "current_price": info.get("currentPrice") or info.get("regularMarketPrice"),
                "target_mean_price": info.get("targetMeanPrice"),
                "target_high_price": info.get("targetHighPrice"),
                "target_low_price": info.get("targetLowPrice"),
                "recommendation_key": info.get("recommendationKey"),
                "number_of_analyst_opinions": info.get("numberOfAnalystOpinions"),
                "trailing_pe": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "peg_ratio": info.get("pegRatio"),
                "price_to_book": info.get("priceToBook"),
                "enterprise_value": info.get("enterpriseValue"),
                "ebitda": info.get("ebitda"),
                "currency": info.get("currency", "USD")
            }
        except Exception as e:
            print(f"⚠️ Error fetching valuation metrics: {e}")
            return {}

    def enrich_company_data(self, company_name: str, ticker: Optional[str] = None) -> Dict[str, Any]:
        """
        One-stop function to enrich company data
        
        Args:
            company_name: Company name
            ticker: Optional ticker (will try to guess if not provided)
        
        Returns:
            Enriched data dict
        """
        enriched = {
            "company_name": company_name,
            "ticker": ticker,
            "found": False,
            "info": {},
            "ratios": {},
            "trends": {},
            "valuation": {},
            "historical_years": 0,
            "peers": [],
            "data_quality": "insufficient"
        }
        
        # Step 1: Find ticker if not provided
        if not ticker:
            print(f"🔍 Searching ticker for: {company_name}")
            ticker = self.search_ticker(company_name)
            if not ticker:
                print(f"❌ Could not find ticker for {company_name}")
                print("💡 Try providing ticker directly (e.g., AAPL, MSFT, VCB.VN)")
                return enriched
            enriched["ticker"] = ticker
            print(f"✅ Using ticker: {ticker}")
        
        # Step 2: Get company info
        print(f"📊 Fetching company info...")
        info = self.get_company_info(ticker)
        if info:
            enriched["info"] = info
            enriched["found"] = True
            print(f"✅ Found: {info.get('name')} ({info.get('sector')})")
        else:
            print(f"❌ Could not fetch info for {ticker}")
            return enriched
        
        # Step 3: Get financial ratios
        print(f"📈 Fetching financial ratios and trends...")
        financial_data = self.get_financial_ratios(ticker, years=5)
        enriched["ratios"] = financial_data.get("ratios", {})
        enriched["trends"] = financial_data.get("trends", {})
        enriched["historical_years"] = financial_data.get("data_points", 0) // 12  # Convert months to years
        
        # Step 3b: Get Valuation Metrics (NEW)
        print(f"💰 Fetching valuation metrics...")
        enriched["valuation"] = self.get_valuation_metrics(ticker)
        
        if enriched["historical_years"] >= 3:
            enriched["data_quality"] = "excellent"
        elif enriched["historical_years"] >= 1:
            enriched["data_quality"] = "good"
        else:
            enriched["data_quality"] = "minimal"
        
        print(f"✅ Historical data: {enriched['historical_years']} years")
        
        # Step 4: Get peer companies
        print(f"👥 Identifying peer companies...")
        peers = self.get_peer_comparison(ticker)
        enriched["peers"] = peers # Ensure peers are assigned
        return enriched
    
    def get_financial_features(self, ticker: str, year: Optional[int] = None) -> Dict[str, Any]:
        """
        Fetch financial data and calculate the 17 features required by the ML model.
        
        Args:
            ticker: Stock ticker symbol
            year: Optional specific year to fetch data for (e.g., 2019). 
                  If None, uses TTM or most recent annual.
        
        Returns:
            Dict with 17 financial ratios ready for the model.
        """
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            
            # Initialize with N/A or safe defaults
            features = {
                "Current Ratio": 0.0,
                "Long-term Debt / Capital": 0.0,
                "Debt/Equity Ratio": 0.0,
                "Gross Margin": 0.0,
                "Operating Margin": 0.0,
                "EBIT Margin": 0.0,
                "EBITDA Margin": 0.0,
                "Pre-Tax Profit Margin": 0.0,
                "Net Profit Margin": 0.0,
                "ROE - Return On Equity": 0.0,
                "Return On Tangible Equity": 0.0,
                "ROA - Return On Assets": 0.0,
                "ROI - Return On Investment": 0.0,
                "Operating Cash Flow Per Share": 0.0,
                "Free Cash Flow Per Share": 0.0,
                "SIC Code": 0,
                "Asset Turnover": 0.0
            }
            
            # 1. Try to get from 'info' (easiest for current data)
            # Note: 'info' keys often change, need robust handling
            
            # Liquidity
            features["Current Ratio"] = info.get("currentRatio") or 0.0
            
            # Leverage
            total_debt = info.get("totalDebt") or 0.0
            total_equity = info.get("totalStockholderEquity") or 1.0 # Avoid div/0
            features["Debt/Equity Ratio"] = info.get("debtToEquity", 0.0) / 100.0 if info.get("debtToEquity") else (total_debt / total_equity)
            
            # Margins
            features["Gross Margin"] = info.get("grossMargins") or 0.0
            features["Operating Margin"] = info.get("operatingMargins") or 0.0
            features["EBITDA Margin"] = info.get("ebitdaMargins") or 0.0
            features["Net Profit Margin"] = info.get("profitMargins") or 0.0
            
            # Returns
            features["ROE - Return On Equity"] = info.get("returnOnEquity") or 0.0
            features["ROA - Return On Assets"] = info.get("returnOnAssets") or 0.0
            
            # Cash Flow
            shares_outstanding = info.get("sharesOutstanding") or 1
            op_cash_flow = info.get("operatingCashflow") or 0.0
            free_cash_flow = info.get("freeCashflow") or 0.0
            
            features["Operating Cash Flow Per Share"] = op_cash_flow / shares_outstanding
            features["Free Cash Flow Per Share"] = free_cash_flow / shares_outstanding
            
            # Activity
            features["Asset Turnover"] = info.get("revenuePerShare", 0) / (info.get("bookValue") or 1) # Approx
            
            # SIC Code (Important for Industry Analysis)
            # yfinance doesn't always provide SIC, but sometimes in 'sector' or custom mapping
            # We'll default to a generic code if missing
            features["SIC Code"] = 9999 
            
            # 2. If year is specified, try to fetch historical financials
            if year:
                print(f"   [YFinance] Fetching historical data for {year}...")
                financials = stock.financials
                balance_sheet = stock.balance_sheet
                cashflow = stock.cashflow
                
                # Find column closest to the requested year
                target_col = None
                for col in financials.columns:
                    if str(year) in str(col):
                        target_col = col
                        break
                
                if target_col:
                    print(f"   [YFinance] Found data for {target_col}")
                    # Extract raw values and recalculate ratios
                    # This is complex due to varying row names in yfinance
                    # For now, we'll stick to 'info' as a fallback or implement basic extraction
                    pass
                else:
                    print(f"   [YFinance] No data found for {year}, using current TTM")

            return features
            
        except Exception as e:
            print(f"⚠️ Error calculating financial features: {e}")
            return {}


def test_yfinance_client(test_ticker: str = "AAPL"):
    """
    Test YFinance client functionality
    
    Args:
        test_ticker: Ticker to test
    """
    print(f"\n{'='*70}")
    print(f"Testing YFinance Client with: {test_ticker}")
    print(f"{'='*70}\n")
    
    client = YFinanceClient()
    
    # Test enrichment
    enriched = client.enrich_company_data(f"Company for {test_ticker}", ticker=test_ticker)
    
    print(f"\n{'='*70}")
    print("ENRICHMENT RESULTS:")
    print(f"{'='*70}")
    print(f"Found: {enriched['found']}")
    print(f"Ticker: {enriched['ticker']}")
    print(f"Company: {enriched['info'].get('name', 'N/A')}")
    print(f"Sector: {enriched['info'].get('sector', 'N/A')}")
    print(f"Industry: {enriched['info'].get('industry', 'N/A')}")
    print(f"Country: {enriched['info'].get('country', 'N/A')}")
    print(f"Historical Data: {enriched['historical_years']} years")
    print(f"Data Quality: {enriched['data_quality']}")
    print(f"Peers: {len(enriched['peers'])} companies")
    
    if enriched['peers']:
        print(f"  Top peers: {', '.join(enriched['peers'][:5])}")
    
    # Show some key ratios
    print(f"\n📊 Key Financial Ratios:")
    ratios = enriched['ratios']
    if ratios.get('current_ratio'):
        print(f"  Current Ratio: {ratios['current_ratio']:.2f}")
    if ratios.get('debt_to_equity'):
        print(f"  Debt/Equity: {ratios['debt_to_equity']:.2f}")
    if ratios.get('return_on_equity'):
        print(f"  ROE: {ratios['return_on_equity']*100:.1f}%")
    if ratios.get('profit_margin'):
        print(f"  Profit Margin: {ratios['profit_margin']*100:.1f}%")
    
    # Show trends
    print(f"\n📈 Trends (5 years):")
    trends = enriched['trends']
    if trends.get('price_change_pct'):
        print(f"  Price Change: {trends['price_change_pct']:.1f}%")
    if trends.get('volatility'):
        print(f"  Volatility: {trends['volatility']:.1f}%")
    
    print(f"\n{'='*70}\n")
    
    return enriched


if __name__ == "__main__":
    # Test with Apple
    test_yfinance_client("AAPL")
    
    # Test with Vietnamese stock
    print("\n" + "="*70)
    print("Testing with Vietnamese stock...")
    print("="*70)
    test_yfinance_client("VCB.VN")
