"""
Document loader for various file formats.
"""

from typing import Dict, Any, Optional
from pathlib import Path
import re

from utils.logger import get_logger
from utils.helpers import is_supported_file, get_file_extension

logger = get_logger(__name__)


class DocumentLoader:
    """Load and extract text from various document formats."""
    
    def __init__(self):
        self._loaders = {
            'pdf': self._load_pdf,
            'docx': self._load_docx,
            'txt': self._load_txt,
            'csv': self._load_csv,
            'xlsx': self._load_xlsx,
            'pptx': self._load_pptx,
            'html': self._load_html,
            'md': self._load_markdown,
        }
    
    def load(self, file_path: str) -> Dict[str, Any]:
        """
        Load a document and extract its text.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Dictionary containing text and metadata
        """
        if not is_supported_file(file_path):
            raise ValueError(f"Unsupported file type: {file_path}")
        
        ext = get_file_extension(file_path)
        loader = self._loaders.get(ext)
        
        if not loader:
            raise ValueError(f"No loader available for file type: {ext}")
        
        logger.info(f"Loading document: {file_path}")
        
        try:
            result = loader(file_path)
            result["file_path"] = file_path
            result["file_name"] = Path(file_path).name
            result["file_type"] = ext
            return result
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise
    
    def _load_pdf(self, file_path: str) -> Dict[str, Any]:
        """Load text from PDF file."""
        try:
            import pypdf
            
            text = ""
            metadata = {}
            
            with open(file_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)
                metadata["page_count"] = len(pdf_reader.pages)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    text += f"\n\n--- Page {page_num + 1} ---\n\n{page_text}"
            
            return {"text": text.strip(), "metadata": metadata}
        except ImportError:
            logger.error("pypdf package not installed. Install with: pip install pypdf")
            raise
        except Exception as e:
            logger.error(f"Error loading PDF: {e}")
            raise
    
    def _load_docx(self, file_path: str) -> Dict[str, Any]:
        """Load text from DOCX file."""
        try:
            from docx import Document
            
            doc = Document(file_path)
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            
            metadata = {
                "paragraph_count": len(doc.paragraphs),
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except ImportError:
            logger.error("python-docx package not installed. Install with: pip install python-docx")
            raise
        except Exception as e:
            logger.error(f"Error loading DOCX: {e}")
            raise
    
    def _load_txt(self, file_path: str) -> Dict[str, Any]:
        """Load text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
            
            metadata = {
                "character_count": len(text),
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    text = file.read()
                return {"text": text.strip(), "metadata": {}}
            except Exception as e:
                logger.error(f"Error loading TXT with encoding: {e}")
                raise
        except Exception as e:
            logger.error(f"Error loading TXT: {e}")
            raise
    
    def _load_csv(self, file_path: str) -> Dict[str, Any]:
        """Load text from CSV file."""
        try:
            import csv
            
            text = ""
            rows = []
            
            with open(file_path, 'r', encoding='utf-8') as file:
                csv_reader = csv.DictReader(file)
                for row in csv_reader:
                    rows.append(row)
                    text += "\n".join([f"{k}: {v}" for k, v in row.items()]) + "\n\n"
            
            metadata = {
                "row_count": len(rows),
                "column_count": len(rows[0]) if rows else 0,
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def _load_xlsx(self, file_path: str) -> Dict[str, Any]:
        """Load text from XLSX file."""
        try:
            import openpyxl
            
            workbook = openpyxl.load_workbook(file_path, read_only=True)
            text = ""
            
            for sheet_name in workbook.sheetnames:
                sheet = workbook[sheet_name]
                text += f"\n\n--- Sheet: {sheet_name} ---\n\n"
                
                for row in sheet.iter_rows(values_only=True):
                    row_text = " | ".join([str(cell) if cell is not None else "" for cell in row])
                    text += row_text + "\n"
            
            metadata = {
                "sheet_count": len(workbook.sheetnames),
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except ImportError:
            logger.error("openpyxl package not installed. Install with: pip install openpyxl")
            raise
        except Exception as e:
            logger.error(f"Error loading XLSX: {e}")
            raise
    
    def _load_pptx(self, file_path: str) -> Dict[str, Any]:
        """Load text from PPTX file."""
        try:
            from pptx import Presentation
            
            prs = Presentation(file_path)
            text = ""
            
            for slide_num, slide in enumerate(prs.slides):
                text += f"\n\n--- Slide {slide_num + 1} ---\n\n"
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
            
            metadata = {
                "slide_count": len(prs.slides),
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except ImportError:
            logger.error("python-pptx package not installed. Install with: pip install python-pptx")
            raise
        except Exception as e:
            logger.error(f"Error loading PPTX: {e}")
            raise
    
    def _load_html(self, file_path: str) -> Dict[str, Any]:
        """Load text from HTML file."""
        try:
            from bs4 import BeautifulSoup
            
            with open(file_path, 'r', encoding='utf-8') as file:
                html_content = file.read()
            
            soup = BeautifulSoup(html_content, 'html.parser')
            
            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()
            
            text = soup.get_text(separator='\n', strip=True)
            
            metadata = {
                "title": soup.title.string if soup.title else "",
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except ImportError:
            logger.error("beautifulsoup4 package not installed. Install with: pip install beautifulsoup4")
            raise
        except Exception as e:
            logger.error(f"Error loading HTML: {e}")
            raise
    
    def _load_markdown(self, file_path: str) -> Dict[str, Any]:
        """Load text from Markdown file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                text = file.read()
            
            metadata = {
                "character_count": len(text),
            }
            
            return {"text": text.strip(), "metadata": metadata}
        except Exception as e:
            logger.error(f"Error loading Markdown: {e}")
            raise
