import sys
import os
import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
sys.path.insert(0, root_dir)

from app.documents.schemas import Document
from app.rag.indexer import index_document

def load_policy(filepath: str) -> Document:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find policy at {filepath}")
    
    filename = os.path.basename(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()
        
    return Document(
        filename=filename,
        pages={1: text}  # Treat the whole policy file as one single "page"
    )

if __name__ == "__main__":
    policy_files = glob.glob(os.path.join(root_dir, "data", "policies", "*.md"))
    
    if not policy_files:
        print("No policies found in data/policies/")
        sys.exit(0)
        
    print(f"Found {len(policy_files)} policies. Indexing...")
    
    for policy_path in policy_files:
        doc = load_policy(policy_path)
        index_document(doc, source_type="policy")
        
    print("Policy indexing complete!")
