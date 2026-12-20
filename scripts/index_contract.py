import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, root_dir)

from app.documents.pdf_loader import load_pdf
from app.rag.indexer import index_document

if __name__ == "__main__":
    pdf_path = "data/samples/creditcards_affiliate_agreement.pdf"
    
    print("Loading PDF...")
    doc = load_pdf(pdf_path)
    
    index_document(doc)