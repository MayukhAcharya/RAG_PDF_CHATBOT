from io import BytesIO
from pypdf import PdfReader

MIN_PAGES = 2


def validate_pdf(data: bytes) -> str | None:
    """Return an error message, or None if the PDF is valid."""
    if b"%PDF-" not in data[:1024]:
        return "This file is not a valid PDF."

    try:
        reader = PdfReader(BytesIO(data))

        # check this first: pages of an encrypted PDF may not be readable
        if reader.is_encrypted:
            return "Encrypted or password-protected PDFs are not supported."

        if len(reader.pages) < MIN_PAGES:
            return f"The PDF must have at least {MIN_PAGES} pages."

        # parse every page to catch damaged content
        for page in reader.pages:
            page.extract_text()
    except Exception:
        return "The PDF appears to be corrupted and could not be read."

    return None
