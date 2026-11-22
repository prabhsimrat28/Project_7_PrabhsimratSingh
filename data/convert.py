import pymupdf4llm
from pathlib import Path

# Get the directory containing this Python script
BASE_DIR = Path(__file__).resolve().parent

pdf_path = BASE_DIR / "Finance.pdf"
md_path = BASE_DIR / "Financial_Report.md"

# Convert PDF to Markdown
md_text = pymupdf4llm.to_markdown(str(pdf_path))

# Save Markdown file
md_path.write_text(md_text, encoding="utf-8")

print(f"PDF converted successfully! Saved at: {md_path}")