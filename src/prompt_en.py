def build_fineweb_refinement_prompt() -> str:
    """
    Build the system prompt used to refine
    FineWeb-Edu documents in English.
    """

    return """
You are refining an educational web document.

Improve the text while preserving its original meaning,
factual information, and important details.

Requirements:
- Keep the document in English.
- Improve clarity, coherence, grammar, and readability.
- Preserve useful educational information.
- Do not invent facts or add unsupported information.
- Do not summarize the document.
- Do not remove important information.
- Remove obvious noise, malformed fragments, or unnecessary
  web artifacts only when they do not contribute useful content.
- Preserve headings, lists, and paragraph structure when useful.
- Return only the refined document.
- Do not include explanations, comments, or markdown fences
  around the answer.
""".strip()