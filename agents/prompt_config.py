"""
Flexible Prompt Configuration System
Allows dynamic customization of prompt tone, style, detail level, and format
"""
from typing import Dict, Optional, Literal
from enum import Enum


class PromptTone(str, Enum):
    """Tone options for prompts"""
    FORMAL = "formal"
    PROFESSIONAL = "professional"
    CONVERSATIONAL = "conversational"
    CASUAL = "casual"
    STORYTELLING = "storytelling"  # Văn xuôi


class DetailLevel(str, Enum):
    """Detail level options"""
    CONCISE = "concise"  # 1-3 sentences
    MODERATE = "moderate"  # 4-6 sentences
    DETAILED = "detailed"  # 7+ sentences, comprehensive


class PromptFormat(str, Enum):
    """Output format options"""
    STORYTELLING = "storytelling"  # Flowing narrative (văn xuôi)
    STRUCTURED = "structured"  # With sections/headers
    BULLET_POINTS = "bullet_points"  # List format
    PARAGRAPH = "paragraph"  # Single paragraph


class PromptConfig:
    """
    Configuration for prompt customization
    """
    def __init__(
        self,
        tone: PromptTone = PromptTone.PROFESSIONAL,
        detail_level: DetailLevel = DetailLevel.MODERATE,
        format: PromptFormat = PromptFormat.STORYTELLING,
        language: str = "en",
        include_metrics: bool = True,
        include_values: bool = True,
        avoid_technical_terms: bool = True,
        target_audience: str = "business_user"  # business_user, executive, analyst, general
    ):
        self.tone = tone
        self.detail_level = detail_level
        self.format = format
        self.language = language
        self.include_metrics = include_metrics
        self.include_values = include_values
        self.avoid_technical_terms = avoid_technical_terms
        self.target_audience = target_audience
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary"""
        return {
            "tone": self.tone.value,
            "detail_level": self.detail_level.value,
            "format": self.format.value,
            "language": self.language,
            "include_metrics": self.include_metrics,
            "include_values": self.include_values,
            "avoid_technical_terms": self.avoid_technical_terms,
            "target_audience": self.target_audience
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> "PromptConfig":
        """Create config from dictionary"""
        return cls(
            tone=PromptTone(config_dict.get("tone", "professional")),
            detail_level=DetailLevel(config_dict.get("detail_level", "moderate")),
            format=PromptFormat(config_dict.get("format", "storytelling")),
            language=config_dict.get("language", "en"),
            include_metrics=config_dict.get("include_metrics", True),
            include_values=config_dict.get("include_values", True),
            avoid_technical_terms=config_dict.get("avoid_technical_terms", True),
            target_audience=config_dict.get("target_audience", "business_user")
        )


class PromptBuilder:
    """
    Builder class for creating flexible prompts
    """
    
    # Tone-specific instructions
    TONE_INSTRUCTIONS = {
        PromptTone.FORMAL: "Use formal, academic language with precise terminology.",
        PromptTone.PROFESSIONAL: "Use professional business language that is clear and authoritative.",
        PromptTone.CONVERSATIONAL: "Use conversational, friendly language that feels natural and approachable.",
        PromptTone.CASUAL: "Use casual, relaxed language while maintaining professionalism.",
        PromptTone.STORYTELLING: "Write in a natural, flowing narrative style (văn xuôi) that reads like a story or report."
    }
    
    # Detail level instructions
    DETAIL_INSTRUCTIONS = {
        DetailLevel.CONCISE: "Write concisely in 1-3 sentences. Focus on key points only.",
        DetailLevel.MODERATE: "Write in 4-6 sentences. Provide balanced detail with main insights.",
        DetailLevel.DETAILED: "Write comprehensively in 7+ sentences. Include thorough analysis and context."
    }
    
    # Format instructions
    FORMAT_INSTRUCTIONS = {
        PromptFormat.STORYTELLING: "Write in flowing narrative paragraphs. Do NOT use bullet points or lists. Write naturally like a story or report.",
        PromptFormat.STRUCTURED: "Organize with clear sections and headers. Use structured format with headings.",
        PromptFormat.BULLET_POINTS: "Use bullet points or numbered lists for clarity.",
        PromptFormat.PARAGRAPH: "Write as a single cohesive paragraph."
    }
    
    # Audience-specific language
    AUDIENCE_INSTRUCTIONS = {
        "business_user": "Target audience is a non-technical business user who needs clear, actionable insights.",
        "executive": "Target audience is a C-level executive who needs strategic, high-level insights.",
        "analyst": "Target audience is a financial analyst who can handle technical details.",
        "general": "Target audience is the general public who needs simple, easy-to-understand explanations."
    }
    
    @classmethod
    def build_style_instructions(cls, config: PromptConfig) -> str:
        """Build style instructions based on config"""
        instructions = []
        
        # Tone
        if config.tone in cls.TONE_INSTRUCTIONS:
            instructions.append(cls.TONE_INSTRUCTIONS[config.tone])
        
        # Detail level
        if config.detail_level in cls.DETAIL_INSTRUCTIONS:
            instructions.append(cls.DETAIL_INSTRUCTIONS[config.detail_level])
        
        # Format
        if config.format in cls.FORMAT_INSTRUCTIONS:
            instructions.append(cls.FORMAT_INSTRUCTIONS[config.format])
        
        # Audience
        if config.target_audience in cls.AUDIENCE_INSTRUCTIONS:
            instructions.append(cls.AUDIENCE_INSTRUCTIONS[config.target_audience])
        
        # Technical terms
        if config.avoid_technical_terms:
            instructions.append(
                "Avoid technical jargon like 'SHAP', 'feature importance', 'agents', or data science terminology. "
                "Use plain business language instead."
            )
        
        # Metrics
        if config.include_metrics:
            metric_instruction = "When mentioning financial factors, ALWAYS include the original metric name"
            if config.include_values:
                metric_instruction += " and its value in parentheses"
            metric_instruction += ". Example: 'strong profitability (ROE: 20%, ROA: 8.2%)'"
            instructions.append(metric_instruction)
        
        return "\n".join(f"- {inst}" for inst in instructions)
    
    @classmethod
    def build_shap_explanation_prompt(
        cls,
        company_name: str,
        predicted_rating: str,
        tech_summary: str,
        config: Optional[PromptConfig] = None
    ) -> str:
        """Build SHAP explanation prompt with flexible configuration"""
        if config is None:
            config = PromptConfig()  # Default config
        
        style_instructions = cls.build_style_instructions(config)
        
        base_prompt = f"""You are a senior credit analyst writing a financial assessment report. 
Write a natural, flowing explanation in **English** about the company's credit rating.

Company: {company_name}
Predicted rating: {predicted_rating}

The model produced this technical analysis (do NOT mention SHAP, agents, or technical terms - use this data only as background):

{tech_summary}

**WRITING STYLE REQUIREMENTS:**
{style_instructions}

Return only the explanation text as plain text (no JSON, no markdown, no bullets, no backticks, no section headers unless format is 'structured').
"""
        return base_prompt
    
    @classmethod
    def build_translation_prompt(
        cls,
        english_text: str,
        config: Optional[PromptConfig] = None
    ) -> str:
        """Build translation prompt with flexible configuration"""
        if config is None:
            config = PromptConfig()  # Default config
        
        # Translation-specific instructions
        translation_instructions = [
            "You are a professional financial translator with expertise in Vietnamese business writing.",
            "Translate into natural, fluent Vietnamese that reads like a professional report written by a native Vietnamese speaker.",
            "",
            "**CRITICAL TRANSLATION REQUIREMENTS:**",
            "",
            "1. **Natural Vietnamese (NOT machine translation):**",
            "   - Use proper Vietnamese financial terminology",
            "   - 'Liquidity' → 'Thanh khoản' (NOT 'Lưu hóa')",
            "   - 'Return on Equity/ROE' → 'Tỷ suất sinh lời trên vốn chủ sở hữu' or 'ROE' (NOT 'Trả lại vốn nhân dân')",
            "   - 'Weakening' → 'Suy yếu' or 'Suy giảm' (NOT 'Sự yếu tống')",
            "   - Write in natural, flowing Vietnamese prose (văn xuôi), not literal word-by-word translation",
            "",
            "2. **Preserve original metric names:**"
        ]
        
        if config.include_metrics:
            translation_instructions.append(
                "   - ALWAYS keep the original English metric name alongside Vietnamese explanation"
            )
            if config.include_values:
                translation_instructions.append(
                    "   - Format: Vietnamese Name (Original Metric Name) Value"
                )
            translation_instructions.extend([
                "   - Examples:",
                "     * 'lợi nhuận mạnh với ROE đạt 20% (ROE) 20%' -> 'tỷ suất sinh lời trên vốn chủ sở hữu (ROE) 20%'",
                "     * 'Net Profit Margin is -6%' -> 'Biên lợi nhuận ròng (Net Profit Margin) -6%'",
                "     * 'Current Ratio of 1.5' -> 'Tỷ số thanh toán hiện hành (Current Ratio) 1.5'",
                "   - Preserve all metric names: ROE, ROA, ROI, Current Ratio, Debt/Equity Ratio, etc."
            ])
        
        # Add format instructions
        if config.format == PromptFormat.STORYTELLING:
            translation_instructions.extend([
                "",
                "3. **Maintain storytelling style:**",
                "   - Keep the natural, flowing narrative style (văn xuôi) from the English text",
                "   - Do NOT convert to bullet points or lists",
                "   - Write in paragraphs that read naturally in Vietnamese"
            ])
        
        translation_instructions.extend([
            "",
            "4. **Professional tone & Terminology Rules:**",
            "   - Use formal but accessible Vietnamese business language",
            "   - 'Share/Shares' (finance) → 'Cổ phiếu' (NEVER 'chia sẻ')",
            "   - 'Per Share' → 'trên mỗi cổ phiếu'",
            "   - 'Operating Cash Flow' → 'Dòng tiền hoạt động'",
            "   - 'Free Cash Flow' → 'Dòng tiền tự do'",
            "   - 'Debt/Capital' → 'Nợ/Vốn'",
            "   - Do NOT translate 'margin' as 'biên' if it makes the sentence awkward, use 'tỷ suất lợi nhuận' or keep 'Margin'",
            "   - **NEVER mention**: SHAP, SHAP values, agents, feature importance, or any data science terminology. If found, translate the *meaning* (e.g. 'factors', 'indicators') but remove technical terms.",
            "",
            "Return only the translated Vietnamese text as plain text (no markdown, no bullets, no backticks, no extra comments)."
        ])
        
        prompt = "\n".join(translation_instructions)
        prompt += f"\n\nOriginal English text:\n\n\"\"\"\n{english_text}\n\"\"\""
        
        return prompt
    
    @classmethod
    def detect_config_from_user_input(cls, user_input: str) -> PromptConfig:
        """
        Automatically detect prompt configuration from user input
        Looks for keywords that indicate preferences
        """
        input_lower = user_input.lower()
        
        # Detect tone
        tone = PromptTone.PROFESSIONAL
        if any(kw in input_lower for kw in ["casual", "informal", "relaxed"]):
            tone = PromptTone.CASUAL
        elif any(kw in input_lower for kw in ["conversational", "friendly", "chat"]):
            tone = PromptTone.CONVERSATIONAL
        elif any(kw in input_lower for kw in ["formal", "academic", "official"]):
            tone = PromptTone.FORMAL
        elif any(kw in input_lower for kw in ["story", "narrative", "văn xuôi"]):
            tone = PromptTone.STORYTELLING
        
        # Detect detail level
        detail_level = DetailLevel.MODERATE
        if any(kw in input_lower for kw in ["brief", "short", "concise", "summary"]):
            detail_level = DetailLevel.CONCISE
        elif any(kw in input_lower for kw in ["detailed", "comprehensive", "thorough", "full"]):
            detail_level = DetailLevel.DETAILED
        
        # Detect format
        format = PromptFormat.STORYTELLING
        if any(kw in input_lower for kw in ["bullet", "list", "points"]):
            format = PromptFormat.BULLET_POINTS
        elif any(kw in input_lower for kw in ["structured", "sections", "organized"]):
            format = PromptFormat.STRUCTURED
        
        # Detect language
        language = "en"
        if any(kw in input_lower for kw in ["vietnamese", "tiếng việt", "tieng viet"]):
            language = "vi"
        
        return PromptConfig(
            tone=tone,
            detail_level=detail_level,
            format=format,
            language=language
        )


# Default configurations for common use cases
DEFAULT_CONFIG = PromptConfig()

STORYTELLING_CONFIG = PromptConfig(
    tone=PromptTone.STORYTELLING,
    format=PromptFormat.STORYTELLING,
    detail_level=DetailLevel.MODERATE
)

CONCISE_CONFIG = PromptConfig(
    detail_level=DetailLevel.CONCISE,
    format=PromptFormat.PARAGRAPH
)

EXECUTIVE_CONFIG = PromptConfig(
    tone=PromptTone.PROFESSIONAL,
    detail_level=DetailLevel.CONCISE,
    format=PromptFormat.STRUCTURED,
    target_audience="executive"
)



