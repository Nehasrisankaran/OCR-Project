import streamlit as st
import google.generativeai as genai
from PIL import Image, ImageEnhance, ImageFilter
from dotenv import load_dotenv
import fitz
import os
import io
import re
import threading
import time

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# ── PROMPTS ───────────────────────────────────────────────

TEXT_PROMPT = """You are a precise OCR engine. Extract all text from this image exactly as written.
- Output extracted text ONLY. No commentary, no labels.
- Preserve line breaks, spacing, and structure.
- Replace any math formula with [EQUATION].
- No text found → output exactly: NO_TEXT_FOUND"""

# ── HELPERS ───────────────────────────────────────────────

def preprocess_image(image):
    image = image.convert("L")
    image = ImageEnhance.Contrast(image).enhance(2.0)
    image = ImageEnhance.Sharpness(image).enhance(2.0)
    image = image.filter(ImageFilter.MedianFilter())
    return image

def extract_single_page(image):
    """Extract text from one PIL image using Gemini."""
    try:
        processed = preprocess_image(image)
        response = model.generate_content([processed, TEXT_PROMPT])
        return response.text.strip()
    except Exception as e:
        return f"[ERROR: {str(e)}]"

def clean_text(text: str) -> str:
    """
    Remove unwanted lines:
    - Author/doctor names: lines containing Dr., B.S.M.S, M.D, Ph.D, etc.
    - Page markers: — Page N — or Page N
    - Empty or whitespace-only lines are preserved as single blank lines
    """
    cleaned_lines = []
    # Patterns to remove entire lines
    remove_patterns = [
        r"—\s*Page\s*\d+\s*—",           # — Page 1 —
        r"^\s*Page\s*\d+\s*$",            # Page 1  (standalone)
        r"\bDr\.?\s+\w+",                 # Dr. Kannan / Dr Kannan
        r"\b(B\.S\.M\.S|M\.D|Ph\.D|M\.B\.B\.S|B\.A\.M\.S|M\.S|BSMS|PhD)\b",  # Degree suffixes
    ]
    combined = re.compile("|".join(remove_patterns), re.IGNORECASE)

    for line in text.split("\n"):
        if combined.search(line):
            continue  # Skip this line entirely
        cleaned_lines.append(line)

    # Collapse 3+ consecutive blank lines into 2
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines))
    return result.strip()

# ── ALL-PAGES PARALLEL EXTRACTION ────────────────────────

def extract_all_threaded(pdf_bytes, total_pages, results, counter, lock):
    """Process all pages in parallel with max 5 concurrent Gemini calls."""

    MAX_THREADS = 5
    semaphore = threading.Semaphore(MAX_THREADS)

    def process_one(idx):
        with semaphore:
            try:
                doc = fitz.open(stream=pdf_bytes, filetype="pdf")
                page = doc[idx]
                pix = page.get_pixmap(dpi=200)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                doc.close()
                text = extract_single_page(image)
            except Exception as e:
                text = f"[ERROR page {idx+1}: {str(e)}]"

            with lock:
                results[idx] = text
                counter[0] += 1

    threads = [threading.Thread(target=process_one, args=(i,), daemon=True)
               for i in range(total_pages)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

# ── UI ────────────────────────────────────────────────────

st.title("📄 Text OCR Chatbot")
st.write("Upload a PDF and extract all text as a clean .txt file!")

if "all_pages_result" not in st.session_state:
    st.session_state.all_pages_result = None
if "all_pages_data" not in st.session_state:
    st.session_state.all_pages_data = {}

uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

if uploaded_file:

    if uploaded_file.type == "application/pdf":
        try:
            st.info("PDF detected!")
            pdf_bytes = uploaded_file.read()
            pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            total_pages = pdf_doc.page_count
            st.write(f"Total pages: {total_pages}")
            pdf_doc.close()

            st.markdown(f"Click below to extract **all {total_pages} pages** at once in parallel.")
            st.caption("⚠️ Uses Gemini API — processes 5 pages at a time. Large PDFs may take 1–3 minutes.")

            if st.button(f"🚀 Extract ALL {total_pages} Pages Now"):

                results     = {}
                counter     = [0]
                lock        = threading.Lock()

                progress_bar = st.progress(0, text="Starting...")
                status_text  = st.empty()

                bg = threading.Thread(
                    target=extract_all_threaded,
                    args=(pdf_bytes, total_pages, results, counter, lock),
                    daemon=True
                )
                bg.start()

                while bg.is_alive():
                    done = counter[0]
                    pct  = done / total_pages
                    progress_bar.progress(pct, text=f"Processing {done}/{total_pages} pages...")
                    status_text.markdown(f"⚙️ **{done}** of **{total_pages}** pages done")
                    time.sleep(0.4)

                bg.join()
                progress_bar.progress(1.0, text="✅ All pages done!")
                status_text.markdown(f"✅ Finished! **{total_pages}** pages extracted.")

                # Build clean combined text — no page headers, no author names
                combined_parts = []
                for i in range(total_pages):
                    raw = results.get(i, "")
                    if not raw or raw.strip() == "NO_TEXT_FOUND":
                        continue
                    cleaned = clean_text(raw)
                    if cleaned:
                        combined_parts.append(cleaned)

                combined = "\n\n".join(combined_parts)

                # Save to session state
                st.session_state.all_pages_result = combined
                st.session_state.all_pages_data   = results

                st.download_button(
                    label="⬇ Download All Pages (.txt)",
                    data=combined,
                    file_name="extracted_text.txt",
                    mime="text/plain",
                    use_container_width=True
                )

                st.divider()
                st.markdown("### 📖 Preview (first 3 pages)")
                preview = "\n\n".join(combined_parts[:3])
                if total_pages > 3:
                    preview += "\n\n*... Download the file to see all pages ...*"
                st.markdown(preview)

            elif st.session_state.all_pages_result:
                st.info("Showing previous extraction. Click the button above to re-extract.")
                st.download_button(
                    label="⬇ Download Previous Result (.txt)",
                    data=st.session_state.all_pages_result,
                    file_name="extracted_text.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"PDF Error: {str(e)}")
            st.stop()

    else:
        st.warning("Please upload a PDF file.")


