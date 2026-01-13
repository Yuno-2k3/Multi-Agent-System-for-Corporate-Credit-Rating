from fpdf import FPDF
import os

class PDFReportGenerator(FPDF):
    def __init__(self, company_name):
        super().__init__()
        self.company_name = company_name
        # Colors
        self.PRIMARY_COLOR = (44, 62, 80)    # Dark Blue
        self.ACCENT_COLOR = (52, 152, 219)   # Light Blue
        self.BG_COLOR = (245, 245, 245)      # Light Gray
        
        self.set_auto_page_break(auto=True, margin=15)
        self.add_page()

    def header(self):
        self.set_font('Arial', 'B', 20)
        self.set_text_color(*self.PRIMARY_COLOR)
        # Logo placeholder or simple line
        self.cell(0, 10, f'CREDIT RATING REPORT', 0, 1, 'C')
        self.set_font('Arial', 'I', 12)
        self.set_text_color(100, 100, 100)
        self.cell(0, 8, f'Company Analysis: {self.company_name}', 0, 1, 'C')
        self.set_line_width(0.5)
        self.set_draw_color(*self.ACCENT_COLOR)
        self.line(10, 25, 200, 25)
        self.ln(15)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_text_color(*self.PRIMARY_COLOR)
        self.set_fill_color(*self.BG_COLOR)
        self.cell(0, 10, f"  {title}", 0, 1, 'L', fill=True)
        self.ln(4)
        self.set_text_color(0, 0, 0) # Reset

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        # Simplify unicode
        try:
            body = body.encode('latin-1', 'replace').decode('latin-1')
        except:
            pass
        self.multi_cell(0, 6, body)
        self.ln()

    def add_metric_row(self, label, value, col_width=90):
        self.cell(col_width, 8, label, 1, 0, 'L')
        self.cell(col_width, 8, str(value), 1, 1, 'R')

    def add_metrics_table(self, metrics):
        self.chapter_title("Financial Highlights")
        self.set_font('Arial', '', 10)
        
        col_width = 90
        
        # Header
        self.set_font('Arial', 'B', 10)
        self.set_fill_color(*self.ACCENT_COLOR)
        self.set_text_color(255, 255, 255)
        self.cell(col_width, 8, "Metric", 1, 0, 'C', fill=True)
        self.cell(col_width, 8, "Value", 1, 1, 'C', fill=True)
        self.set_text_color(0, 0, 0)
        
        for key, value in metrics.items():
            if key == "Company Name": continue
            
            str_value = str(value)
            try:
                val_float = float(value)
                if any(x in key.lower() for x in ["margin", "return", "roe", "roa", "growth"]):
                     str_value = f"{val_float:.2%}"
                else:
                     str_value = f"{val_float:.2f}"
            except:
                pass
            
            safe_key = key.encode('latin-1', 'replace').decode('latin-1')
            safe_val = str_value.encode('latin-1', 'replace').decode('latin-1')

            self.set_font('Arial', '', 10)
            self.cell(col_width, 8, safe_key, 1, 0, 'L')
            self.cell(col_width, 8, safe_val, 1, 1, 'R')
        self.ln(5)

    def add_investment_section(self, inv_data):
        self.chapter_title("Investment Analysis")
        
        recommendation = inv_data.get('recommendation', 'N/A')
        rationale = inv_data.get('rationale', 'N/A')
        
        # Recommendation Banner
        self.set_font('Arial', 'B', 12)
        color = (0, 128, 0) if "YES" in recommendation.upper() else (128, 0, 0)
        self.set_text_color(*color)
        self.cell(0, 8, f"Recommendation: {recommendation}", 0, 1, 'L')
        self.set_text_color(0, 0, 0)
        self.ln(2)
        
        self.set_font('Arial', 'B', 11)
        self.cell(0, 6, "Rationale:", 0, 1)
        self.set_font('Arial', '', 11)
        
        safe_rat = rationale.encode('latin-1', 'replace').decode('latin-1')
        self.multi_cell(0, 6, safe_rat)
        self.ln(5)

    def add_images(self, image_paths):
        self.chapter_title("Visualizations")
        for img_path in image_paths:
            if os.path.exists(img_path):
                try:
                    self.image(img_path, w=170)
                    self.ln(5)
                except Exception as e:
                    print(f"Failed to add image {img_path}: {e}")

def generate_credit_report_pdf(company_name, rating, pd, drivers, metrics, rationale, investment_data, chart_paths, output_path):
    # Ensure folder existence
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    safe_company = company_name.encode('latin-1', 'replace').decode('latin-1')
    pdf = PDFReportGenerator(safe_company)
    
    # Dashboard / Executive Summary
    pdf.chapter_title("Executive Summary")
    
    # Rating Box
    pdf.set_font('Arial', 'B', 30)
    pdf.set_text_color(0, 100, 0) # Dark Green
    pdf.cell(0, 15, f"{rating}", 0, 1, 'C')
    
    pdf.set_font('Arial', '', 12)
    pdf.set_text_color(0, 0, 0)
    pd_str = f"{pd:.2%}" if isinstance(pd, (int, float)) else str(pd)
    pdf.cell(0, 8, f"Probability of Default: {pd_str}", 0, 1, 'C')
    pdf.ln(5)
    
    pdf.chapter_title("Rating Rationale")
    safe_rationale = rationale.encode('latin-1', 'replace').decode('latin-1')
    pdf.chapter_body(safe_rationale)
    
    # Financials
    if metrics:
        pdf.add_metrics_table(metrics)
        
    # Risk Drivers
    if drivers:
        pdf.chapter_title("Key Risk Drivers (SHAP)")
        for driver in drivers:
             feature = driver.get('agent', driver.get('feature', 'Unknown'))
             impact = driver.get('shap_value', 0)
             desc = "Positive Impact" if impact > 0 else "Negative Impact"
             color = "+ " if impact > 0 else "- "
             
             safe_feature = str(feature).encode('latin-1', 'replace').decode('latin-1')
             
             pdf.set_font('Arial', 'B', 10)
             pdf.cell(10, 6, color, 0, 0)
             pdf.cell(90, 6, safe_feature, 0, 0)
             pdf.set_font('Arial', '', 10)
             pdf.cell(50, 6, f"{impact:.4f} ({desc})", 0, 1)
        pdf.ln()

    # Investment
    if investment_data:
        pdf.add_investment_section(investment_data)
        
    # Charts
    if chart_paths:
        pdf.add_images(chart_paths)
        
    # Disclaimer
    pdf.ln(10)
    pdf.set_font('Arial', 'I', 8)
    pdf.set_text_color(150, 150, 150)
    pdf.multi_cell(0, 5, "Disclaimer: Generated by AI. Financial data should be verified. Not investment advice.")

    pdf.output(output_path)
    return output_path
