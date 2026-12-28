import fitz


def extract_pdf(file_path):

    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        if text.strip():

            pages.append({
                "text": text,
                "page": page_number + 1
            })

    document.close()

    return pages