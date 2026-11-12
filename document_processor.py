
import re
import html
import hashlib
from pathlib import Path

import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. RESEARCH PAPER SECTION HEADINGS
# ==========================================

SECTION_ALIASES = {

    "abstract": "Abstract",

    "introduction": "Introduction",
    "background": "Background",
    "problem statement": "Problem Statement",
    "research objectives": "Research Objectives",

    "related work": "Related Work",
    "literature review": "Related Work",
    "review of literature": "Related Work",

    "methodology": "Methodology",
    "method": "Methodology",
    "methods": "Methodology",
    "proposed method": "Methodology",
    "proposed approach": "Methodology",
    "materials and methods": "Methodology",

    "dataset": "Dataset",
    "datasets": "Dataset",
    "dataset description": "Dataset",
    "data collection": "Dataset",
    "data description": "Dataset",

    "experiments": "Experiments",
    "experimental setup": "Experiments",
    "experimental design": "Experiments",
    "implementation": "Experiments",
    "evaluation": "Experiments",
    "performance evaluation": "Experiments",

    "results": "Results",
    "experimental results": "Results",
    "evaluation results": "Results",
    "results and analysis": "Results",

    "results and discussion": "Results and Discussion",

    "discussion": "Discussion",

    "limitations": "Limitations",
    "study limitations": "Limitations",
    "limitations and challenges": "Limitations",

    "limitations and future work": "Limitations and Future Work",

    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "concluding remarks": "Conclusion",

    "future work": "Future Work",
    "future directions": "Future Work",
    "future scope": "Future Work",

    "conclusion and future work": "Conclusion and Future Work",

    "references": "END",
    "bibliography": "END"
}


# ==========================================
# 2. DETECT SECTION HEADINGS
# ==========================================

def detect_section_heading(line):

    line = re.sub(r"\s+", " ", line.strip())

    if not line or len(line) > 100:
        return None

    if len(line.split()) > 12:
        return None

    # Remove numbering: 1., 2.1, III., etc.
    heading = re.sub(
        r"^(?:(?:\d+(?:\.\d+)*)|(?:[IVXLCDM]+))[.)]?\s+",
        "",
        line,
        flags=re.IGNORECASE
    )

    heading = heading.replace("&", " and ")

    heading = re.sub(
        r"[\s:.\-–—]+$",
        "",
        heading
    )

    heading = re.sub(
        r"[^a-zA-Z0-9 ]",
        "",
        heading
    ).lower()

    heading = " ".join(heading.split())

    return SECTION_ALIASES.get(heading)


# ==========================================
# 3. TEXT CLEANING
# ==========================================

def text_preprocessing(text):

    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove unwanted characters
    text = text.replace("\x00", "")
    text = text.replace("\u00ad", "")

    # Join hyphenated words
    text = re.sub(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)",
        "",
        text
    )

    # Normalize spaces and tabs
    text = re.sub(r"[ \t]+", " ", text)

    # Replace single line breaks
    text = re.sub(
        r"(?<!\n)\n(?!\n)",
        " ",
        text
    )

    # Normalize blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# 4. EXTRACT PAPER TITLE
# ==========================================

def get_paper_title(pdf, filename):

    metadata = pdf.metadata or {}

    title = str(metadata.get("title") or "").strip()

    if title and title.lower() != "untitled":
        return title

    # Try extracting title from first page
    first_page = pdf[0].get_text("text", sort=True)

    for line in first_page.splitlines():

        line = line.strip()

        if 15 <= len(line) <= 250:
            return line

    return Path(filename).stem


# ==========================================
# 5. EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf_text(file_bytes, filename):

    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    # Generate unique paper ID using file content
    paper_id = hashlib.sha256(
        file_bytes
    ).hexdigest()[:16]

    documents = []

    try:

        with pymupdf.open(
            stream=file_bytes,
            filetype="pdf"
        ) as pdf:

            if pdf.needs_pass:
                raise ValueError(
                    "PDF is password protected."
                )

            if len(pdf) == 0:
                raise ValueError("PDF has no pages.")

            total_pages = len(pdf)

            title = get_paper_title(
                pdf,
                filename
            )

            current_section = "Full Text"
            found_heading = False
            stop_reading = False

            # Process every PDF page
            for page_number, page in enumerate(pdf, start=1):

                if stop_reading:
                    break

                page_text = page.get_text(
                    "text",
                    sort=True
                )

                if not page_text.strip():
                    continue

                page_sections = {}

                # Process individual lines
                for line in page_text.splitlines():

                    section = detect_section_heading(line)

                    # Stop at references
                    if section == "END":

                        stop_reading = True
                        break

                    if section:

                        current_section = section
                        found_heading = True

                        continue

                    page_sections.setdefault(
                        current_section, []
                    ).append(line)

                # Create document for each section on page
                for section, lines in page_sections.items():

                    content = text_preprocessing(
                        "\n".join(lines)
                    )

                    if not content:
                        continue

                    documents.append(

                        Document(

                            page_content=(
                                f"Paper Title: {title}\n"
                                f"Section: {section}\n\n"
                                f"{content}"
                            ),

                            metadata={

                                "paper_id": paper_id,

                                "title": title,

                                "source": filename,

                                "source_type": "uploaded_pdf",

                                "section": section,

                                "page_number": page_number,

                                "total_pages": total_pages

                            }
                        )
                    )

    except ValueError:
        raise

    except Exception as e:

        raise ValueError(
            f"Unable to process PDF: {str(e)}"
        ) from e

    if not documents:

        raise ValueError(
            "No extractable text found. OCR may be required."
        )

    # Fallback when no standard headings are detected
    if not found_heading:

        for doc in documents:

            doc.metadata["section"] = "Full Text"

    return documents


# ==========================================
# 6. SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

def split_documents(
    documents,
    chunk_size=1000,
    chunk_overlap=200
):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk overlap.")

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=chunk_size,

        chunk_overlap=chunk_overlap,

        length_function=len,

        separators=[
            "\n\n",
            "\n",
            " ",
            ""
        ],

        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    # Add unique chunk IDs
    for chunk in chunks:

        metadata = dict(chunk.metadata)

        paper_id = metadata["paper_id"]

        page = metadata["page_number"]

        section = metadata["section"]

        start = metadata.get("start_index", 0)

        metadata["chunk_id"] = (
            f"{paper_id}:{page}:{section}:{start}"
        )

        chunk.metadata = metadata

    return chunks
