"""
Visualization Agent for Credit Rating System
Generates interactive charts for credit analysis
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
import base64

class VisualizationAgent:
    """
    Generates interactive visualizations for credit rating analysis
    Priority charts: SHAP Waterfall, SHAP Feature Importance, Radar Chart
    """
    
    # Professional color scheme (S&P inspired)
    COLORS = {
        'AAA': '#006400',  # Dark green
        'AA': '#228B22',   # Forest green
        'A': '#90EE90',    # Light green
        'BBB': '#FFD700',  # Gold
        'BB': '#FFA500',   # Orange
        'B': '#FF6347',    # Tomato
        'CCC/D': '#8B0000' # Dark red
    }
    
    RATING_ORDER = ['AAA', 'AA', 'A', 'BBB', 'BB', 'B', 'CCC/D']
    
    def __init__(self):
        """Initialize visualization agent with default styles"""
        self.chart_template = 'plotly_white'
        self.font_family = 'Arial, sans-serif'
    
    # ========================================================================
    # PRIORITY 1: SHAP WATERFALL CHART (Most Important)
    # ========================================================================
    
    def create_shap_waterfall(
        self, 
        shap_data: Dict[str, Any], 
        company_name: str,
        base_value: float = 0.0
    ) -> go.Figure:
        """
        Create SHAP waterfall chart showing how features contribute to rating
        """
        if not shap_data or 'feature_importance' not in shap_data:
            return self._create_empty_chart("No SHAP data available")
        
        feature_importance = shap_data['feature_importance'][:10]  # Top 10
        
        # Prepare data for waterfall
        features = []
        values = []
        cumulative = base_value
        cumulative_values = [cumulative]
        
        for item in feature_importance:
            agent = item.get('agent', 'Unknown')
            rating_class = item.get('rating_class', 'N/A')
            shap_value = item.get('shap_value', 0)
            
            feature_name = f"{agent} → {rating_class}"
            features.append(feature_name)
            values.append(shap_value)
            cumulative += shap_value
            cumulative_values.append(cumulative)
        
        # Add final prediction
        features.append('Final Rating')
        predicted_rating = shap_data.get('predicted_rating', 'N/A')
        
        # Create waterfall chart
        fig = go.Figure(go.Waterfall(
            name="SHAP",
            orientation="v",
            measure=["relative"] * len(values) + ["total"],
            x=features,
            textposition="outside",
            text=[f"{v:+.3f}" for v in values] + [predicted_rating],
            y=values + [cumulative],
            connector={"line": {"color": "rgb(63, 63, 63)"}},
            increasing={"marker": {"color": "#90EE90"}},
            decreasing={"marker": {"color": "#FF6347"}},
            totals={"marker": {"color": "#4169E1"}}
        ))
        
        fig.update_layout(
            title=f"SHAP Waterfall: {company_name}",
            xaxis_title="Feature Contributions",
            yaxis_title="SHAP Value (Impact on Rating)",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=600,
            showlegend=False,
            xaxis={'tickangle': -45}
        )
        
        return fig
    

    
    # ========================================================================
    # PRIORITY 3: RADAR CHART (Company vs Industry)
    # ========================================================================
    
    def create_radar_chart(
        self,
        company_features: Dict[str, float],
        industry_benchmarks: Dict[str, float],
        company_name: str,
        industry_name: str = "Industry Average"
    ) -> go.Figure:
        """
        Create radar chart comparing company metrics with industry benchmarks
        """
        # Select key metrics for radar chart
        key_metrics = [
            'Current Ratio',
            'ROE - Return On Equity',
            'Net Profit Margin',
            'Operating Margin',
            'Asset Turnover',
            'Debt/Equity Ratio'  # Will be inverted (lower is better)
        ]
        
        categories = []
        company_values = []
        industry_values = []
        
        for metric in key_metrics:
            if metric in company_features:
                categories.append(metric.replace(' - ', '\n'))
                
                # Normalize to 0-100 scale
                company_val = company_features.get(metric, 0)
                industry_val = industry_benchmarks.get(metric, company_val)
                
                # Invert Debt/Equity (lower is better)
                if 'Debt' in metric and company_val > 0:
                    company_val = 100 / (1 + company_val)
                    industry_val = 100 / (1 + industry_val)
                
                # Normalize percentile (0-100)
                if company_val < 0:
                    company_val = 0
                elif company_val > 100:
                    company_val = min(company_val / 2, 100)  # Scale down high values
                
                company_values.append(company_val)
                industry_values.append(industry_val)
        
        # Create radar chart
        fig = go.Figure()
        
        # Industry benchmark (fill)
        fig.add_trace(go.Scatterpolar(
            r=industry_values + [industry_values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor='rgba(135, 206, 250, 0.3)',
            line=dict(color='rgba(135, 206, 250, 1)', width=2),
            name=industry_name
        ))
        
        # Company (overlay)
        fig.add_trace(go.Scatterpolar(
            r=company_values + [company_values[0]],
            theta=categories + [categories[0]],
            fill='toself',
            fillcolor='rgba(255, 99, 71, 0.3)',
            line=dict(color='rgba(255, 99, 71, 1)', width=3),
            name=company_name
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title=f"Financial Profile: {company_name} vs {industry_name}",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=600,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.1,
                xanchor="center",
                x=0.5
            )
        )
        
        return fig
    
    # ========================================================================
    # PRIORITY 4: RATING DISTRIBUTION BAR CHART (SINGLE COMPANY)
    # ========================================================================
    
    def create_rating_distribution(
        self,
        rating_probs: List[float],
        predicted_rating: str,
        company_name: str
    ) -> go.Figure:
        """
        Create bar chart showing probability distribution across rating classes
        for a single company.
        """
        if len(rating_probs) != len(self.RATING_ORDER):
            return self._create_empty_chart("Invalid rating probabilities")
        
        ratings = self.RATING_ORDER
        colors = [self.COLORS[r] for r in ratings]
        opacities = [0.9 if r == predicted_rating else 0.5 for r in ratings]
        
        fig = go.Figure(go.Bar(
            x=ratings,
            y=[p * 100 for p in rating_probs],
            marker=dict(
                color=colors,
                opacity=opacities,
                line=dict(
                    color=['black' if r == predicted_rating else 'white' for r in ratings],
                    width=[3 if r == predicted_rating else 0 for r in ratings]
                )
            ),
            text=[f"{p*100:.1f}%" for p in rating_probs],
            textposition='outside'
        ))
        
        fig.update_layout(
            title=f"Rating Probability Distribution: {company_name}",
            xaxis_title="Credit Rating",
            yaxis_title="Probability (%)",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=500,
            showlegend=False,
            yaxis=dict(range=[0, max(rating_probs) * 110])
        )
        
        max_prob = max(rating_probs)
        max_idx = rating_probs.index(max_prob)
        fig.add_annotation(
            x=ratings[max_idx],
            y=max_prob * 100 + 5,
            text=f"Predicted: {predicted_rating}",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="black",
            font=dict(size=14, color="black", family=self.font_family)
        )
        
        return fig
    
    # ========================================================================
    # MULTI-COMPANY COMPARISON CHARTS
    # ========================================================================
    
    def create_multi_company_rating_bar(
        self,
        companies: List[Dict[str, Any]]
    ) -> go.Figure:
        """
        Compare credit ratings for 2–3 companies on a bar chart.
        
        Each item in `companies` should be:
        {"company_name": str, "rating": str}
        """
        if not companies:
            return self._create_empty_chart("No companies to compare")
        
        names = []
        rating_indices = []
        colors = []
        
        rating_to_index = {r: i for i, r in enumerate(self.RATING_ORDER)}
        
        for item in companies:
            name = item.get("company_name", "Company")
            rating = item.get("rating") or item.get("predicted_rating")
            if rating not in self.RATING_ORDER:
                continue
            names.append(name)
            rating_indices.append(rating_to_index[rating])
            colors.append(self.COLORS.get(rating, "#999999"))
        
        if not names:
            return self._create_empty_chart("No valid ratings to compare")
        
        fig = go.Figure(go.Bar(
            x=names,
            y=rating_indices,
            marker=dict(color=colors),
            text=[self.RATING_ORDER[i] for i in rating_indices],
            textposition="outside"
        ))
        
        fig.update_layout(
            title="Rating Comparison (higher bar = better rating)",
            xaxis_title="Company",
            yaxis_title="Rating Level (AAA=0 ... CCC/D=6)",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=500,
            yaxis=dict(
                tickmode="array",
                tickvals=list(range(len(self.RATING_ORDER))),
                ticktext=self.RATING_ORDER
            ),
            showlegend=False
        )
        
        return fig
    
    def create_multi_company_ratios_bar(
        self,
        company_features: Dict[str, Dict[str, float]],
        metrics: Optional[List[str]] = None
    ) -> go.Figure:
        """
        Grouped bar chart comparing key financial ratios across companies.
        
        company_features: {company_name: {feature_name: value, ...}, ...}
        """
        if not company_features:
            return self._create_empty_chart("No financial data to compare")
        
        if metrics is None:
            metrics = [
                "Current Ratio",
                "Debt/Equity Ratio",
                "Gross Margin",
                "Operating Margin",
                "EBITDA Margin",
                "Net Profit Margin",
                "ROE - Return On Equity",
                "ROA - Return On Assets",
                "ROI - Return On Investment",
                "Asset Turnover",
            ]
        
        fig = go.Figure()
        metric_labels = [m.replace(" - ", "<br>") for m in metrics]
        
        for company_name, feats in company_features.items():
            values = []
            for m in metrics:
                v = feats.get(m, 0)
                try:
                    v = float(v)
                except Exception:
                    v = 0.0
                values.append(v)
            fig.add_trace(go.Bar(
                x=metric_labels,
                y=values,
                name=company_name
            ))
        
        fig.update_layout(
            title="Financial Ratios Comparison",
            xaxis_title="Metric",
            yaxis_title="Value",
            barmode="group",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=600
        )
        
        return fig
    
    def create_multi_company_radar(
        self,
        company_features: Dict[str, Dict[str, float]],
        metrics: Optional[List[str]] = None
    ) -> go.Figure:
        """
        Radar chart showing multiple companies on the same axes.
        
        company_features: {company_name: {feature_name: value, ...}, ...}
        """
        if not company_features:
            return self._create_empty_chart("No financial data to compare")
        
        if metrics is None:
            metrics = [
                "Current Ratio",
                "ROE - Return On Equity",
                "ROA - Return On Assets",
                "Net Profit Margin",
                "EBITDA Margin",
                "Operating Margin",
                "Asset Turnover",
                "Debt/Equity Ratio",
            ]
        
        categories = [m.replace(" - ", "\n") for m in metrics]
        
        fig = go.Figure()
        
        for company_name, feats in company_features.items():
            values = []
            for m in metrics:
                v = feats.get(m, 0)
                try:
                    v = float(v)
                except Exception:
                    v = 0.0
                
                if "Debt/Equity" in m and v > 0:
                    v = 100 / (1 + v)
                if v < 0:
                    v = 0
                elif v > 100:
                    v = min(v / 2, 100)
                values.append(v)
            
            if not values:
                continue
            
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name=company_name
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            title="Multi-Company Financial Radar",
            template=self.chart_template,
            font=dict(family=self.font_family, size=12),
            height=600,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.1,
                xanchor="center",
                x=0.5
            )
        )
        
        return fig
    
    # ========================================================================
    # HELPER: Empty Chart
    # ========================================================================
    
    def _create_empty_chart(self, message: str) -> go.Figure:
        """Create empty chart with message"""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16, color="gray")
        )
        fig.update_layout(
            template=self.chart_template,
            height=400,
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, showticklabels=False, zeroline=False)
        )
        return fig
    
    # ========================================================================
    # EXPORT FUNCTIONS
    # ========================================================================
    
    def export_chart_html(self, fig: go.Figure, filename: str):
        """Export chart to standalone HTML file"""
        fig.write_html(filename, include_plotlyjs='cdn')
    
    def export_chart_png(self, fig: go.Figure, filename: str):
        """Export chart to PNG (requires kaleido)"""
        try:
            fig.write_image(filename, width=1200, height=800, engine="kaleido")
        except Exception as e:
            print(f"Warning: Could not export to PNG: {e}")
            print("Install kaleido: pip install kaleido")
    
    def get_chart_base64(self, fig: go.Figure) -> str:
        """Get chart as base64 encoded string for embedding"""
        img_bytes = fig.to_image(format="png", width=1200, height=800)
        return base64.b64encode(img_bytes).decode()


def visualize_credit_analysis(
    result: Dict[str, Any],
    company_name: str,
    industry_benchmarks: Optional[Dict[str, float]] = None
) -> Dict[str, go.Figure]:
    """
    Generate all relevant charts for a credit analysis result
    """
    viz = VisualizationAgent()
    charts = {}
    
    # 1. SHAP Waterfall (if SHAP data available)
    shap_data = result.get('shap_values', {})
    if shap_data:
        charts['shap_waterfall'] = viz.create_shap_waterfall(shap_data, company_name)

    
    # 2. Rating Distribution
    quant_result = result.get('quantitative_result', {})
    rating_probs = quant_result.get('rating_probs')
    predicted_rating = quant_result.get('predicted_rating')
    
    if rating_probs is not None and predicted_rating:
        if isinstance(rating_probs, np.ndarray):
            rating_probs = rating_probs.tolist()
        charts['rating_distribution'] = viz.create_rating_distribution(
            rating_probs, predicted_rating, company_name
        )
    
    # 3. Radar Chart (if benchmarks available)
    if industry_benchmarks:
        company_features = result.get('quantitative_features', {})
        charts['radar_chart'] = viz.create_radar_chart(
            company_features, industry_benchmarks, company_name
        )
    
    return charts
