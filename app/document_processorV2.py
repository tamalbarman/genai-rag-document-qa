import logging
from typing import List, Optional
from pypdf import PdfReader

# Setup basic logging to catch errors without crashing the script
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_text_from_pdf(file_path: str) -> str:
    """Extracts cleaned text from a PDF file with error handling."""
    try:
        reader = PdfReader(file_path)
        extracted_pages = []

        for i, page in enumerate(reader.pages):
            # 'layout' mode often preserves the visual structure better
            page_text = page.extract_text(extraction_mode="layout") 
            if page_text:
                extracted_pages.append(page_text.strip())
            else:
                logger.warning(f"Page {i} in {file_path} is empty or unreadable.")

        return "\n\n".join(extracted_pages)
    
    except Exception as e:
        logger.error(f"Failed to read PDF {file_path}: {e}")
        return ""

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> List[str]:
    """
    Chunks text by looking for the nearest whitespace to avoid cutting words.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        
        if end < text_len:
            last_space = text.rfind(' ', start, end)
            if last_space != -1:
                end = last_space

        chunks.append(text[start:end].strip())
        
        # Move the start pointer back by the overlap
        start = end - overlap
        
        # Safety check: ensure we are actually moving forward
        if start >= end:
            start = end + 1

    return [c for c in chunks if c] # Remove empty chunks
