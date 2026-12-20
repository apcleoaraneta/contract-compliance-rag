import os
import tempfile
from typing import Any, Dict, List

import pymupdf


def generate_annotated_pdf(
    original_pdf_path: str,
    findings: List[Dict[str, Any]],
    output_path: str = None,
) -> str:
    """
    Takes an existing contract PDF and burns highlight annotations
    onto the pages where policy violations were found.
    Writes output atomically and returns the path to the annotated PDF file.
    """
    if not os.path.exists(original_pdf_path):
        raise FileNotFoundError(f"PDF not found at {original_pdf_path}")

    if output_path is None:
        base, ext = os.path.splitext(original_pdf_path)
        output_path = f"{base}_ANNOTATED{ext}"

    abs_output = os.path.abspath(output_path)
    out_dir = os.path.dirname(abs_output)
    os.makedirs(out_dir, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(dir=out_dir, prefix=".annot_", suffix=".pdf")
    os.close(fd)

    try:
        with pymupdf.open(original_pdf_path) as doc:
            for finding in findings:
                page_num = finding.get("page")
                if not page_num or not isinstance(page_num, int) or page_num > len(doc) or page_num < 1:
                    continue

                page = doc[page_num - 1]

                severity = str(finding.get("severity", "LOW")).upper()
                if severity in ["HIGH", "CRITICAL"]:
                    color = (1.0, 0.3, 0.3)
                elif severity == "MEDIUM":
                    color = (1.0, 0.7, 0.2)
                else:
                    color = (1.0, 1.0, 0.2)

                search_terms = []
                excerpt = finding.get("contract_excerpt")
                if excerpt and len(excerpt.strip()) > 3:
                    search_terms.append(excerpt.strip())

                val = finding.get("contract_value")
                if val and len(val.strip()) > 2 and val.lower() not in ("none", "n/a"):
                    search_terms.append(val.strip())

                cat = finding.get("category", "")
                if cat:
                    search_terms.append(cat)

                highlighted = False
                for term in search_terms:
                    rects = page.search_for(term)
                    if rects:
                        for r in rects:
                            annot = page.add_highlight_annot(r)
                            annot.set_colors(stroke=color)
                            issue_desc = finding.get("issue") or finding.get("category")
                            annot.set_info(content=f"[{severity}] {issue_desc}")
                            annot.update()
                        highlighted = True
                        break

                if not highlighted and excerpt:
                    words = [w for w in excerpt.split() if len(w) > 3][:3]
                    short_phrase = " ".join(words)
                    if short_phrase:
                        rects = page.search_for(short_phrase)
                        for r in rects:
                            annot = page.add_highlight_annot(r)
                            annot.set_colors(stroke=color)
                            annot.update()

            doc.save(tmp_path)

        os.replace(tmp_path, abs_output)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return output_path
