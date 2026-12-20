import json
import os
import shutil
import sys
import tempfile
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT_DIR)

TMP_DIR = tempfile.mkdtemp(prefix="contract_rag_eval_")
os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(TMP_DIR, 'eval.db')}"
os.environ["QDRANT_URL"] = ""

from qdrant_client import QdrantClient

from app.documents.schemas import Document
from app.rag.indexer import index_document
from app.review.pipeline import ALL_CATEGORIES, run_all_reviews
from app.storage import database, models, vector_store

database.Base.metadata.create_all(bind=database.engine)
vector_store._client = QdrantClient(path=os.path.join(TMP_DIR, "qdrant"))


def run_evaluation():
    dataset_path = os.path.join(os.path.dirname(__file__), "dataset.json")
    with open(dataset_path, "r", encoding="utf-8") as f:
        contracts = json.load(f)

    tp = fp = tn = fn = 0
    schema_passes = 0
    total_cases = 0
    details = []
    started = time.time()

    for item in contracts:
        pages = {int(k): v for k, v in item["pages"].items()}
        doc = Document(filename=item["filename"], pages=pages)
        print(f"\nIndexing {doc.filename}...")
        index_document(doc, source_type="contract")

        print(f"Reviewing {doc.filename} across {len(ALL_CATEGORIES)} categories...")
        review = run_all_reviews(doc.document_id, categories=ALL_CATEGORIES)
        by_cat = {c["category_analyzed"]: c for c in review.get("categories", [])}

        for cat in ALL_CATEGORIES:
            total_cases += 1
            expected = bool(item["expected_violations"][cat])
            cat_res = by_cat.get(cat)
            if cat_res is not None:
                schema_passes += 1
                findings = cat_res.get("findings", [])
                predicted = any(bool(f.get("requires_review")) for f in findings)
            else:
                findings = []
                predicted = False

            if expected and predicted:
                tp += 1
                outcome = "TP"
            elif not expected and predicted:
                fp += 1
                outcome = "FP"
            elif not expected and not predicted:
                tn += 1
                outcome = "TN"
            else:
                fn += 1
                outcome = "FN"

            details.append({
                "contract": item["id"],
                "category": cat,
                "expected_violation": expected,
                "predicted_violation": predicted,
                "outcome": outcome,
                "findings_count": len(findings),
            })

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else 0.0
    schema_pass_rate = schema_passes / total_cases if total_cases else 0.0
    elapsed = round(time.time() - started, 1)

    summary = {
        "total_cases": total_cases,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_alarm_rate": round(false_alarm_rate, 4),
        "schema_pass_rate": round(schema_pass_rate, 4),
        "elapsed_seconds": elapsed,
        "mismatches": [d for d in details if d["outcome"] in ("FP", "FN")],
        "details": details,
    }

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Total Cases:       {total_cases} (TP={tp}, FP={fp}, TN={tn}, FN={fn})")
    print(f"Precision:         {precision:.1%}")
    print(f"Recall:            {recall:.1%}")
    print(f"F1 Score:          {f1:.1%}")
    print(f"False-Alarm Rate:  {false_alarm_rate:.1%}")
    print(f"Schema Pass Rate:  {schema_pass_rate:.1%}")
    print(f"Elapsed:           {elapsed}s")
    if summary["mismatches"]:
        print("\nMismatches:")
        for m in summary["mismatches"]:
            print(f"  - {m['contract']} / {m['category']}: expected={m['expected_violation']}, predicted={m['predicted_violation']} ({m['outcome']})")
    else:
        print("\nMismatches: None!")


if __name__ == "__main__":
    try:
        run_evaluation()
    finally:
        try:
            vector_store._client.close()
        except Exception:
            pass
        try:
            database.engine.dispose()
        except Exception:
            pass
        shutil.rmtree(TMP_DIR, ignore_errors=True)
