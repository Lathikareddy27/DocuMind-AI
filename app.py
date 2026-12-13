
from pypdf import PdfReader

# Step 1: Read the PDF
pdf_path = "documents/Machine_Learning.pdf"
reader = PdfReader(pdf_path)

# Step 2: Set chunking values
chunk_size = 100
overlap = 20
step = chunk_size - overlap

# Step 3: Create an empty list
all_chunks = []

# Step 4: Read every page
for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    # Convert page text into words
    words = text.split()

    # Step 5: Divide words into chunks
    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            continue

        chunk_text = " ".join(chunk_words)

        # Step 6: Create metadata
        chunk_data = {
            "chunk_id": len(all_chunks) + 1,
            "source": "Machine_Learning.pdf",
            "page": page_number,
            "chunk_index": (start // step) + 1,
            "text": chunk_text
        }

        all_chunks.append(chunk_data)

# Step 7: Display the results
print("PDF processing completed!")
print("Total pages:", len(reader.pages))
print("Total chunks:", len(all_chunks))

# Display first 3 chunks
for chunk in all_chunks[:3]:

    print("\n--------------------------")
    print("Chunk ID:", chunk["chunk_id"])
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Chunk Index:", chunk["chunk_index"])
    print("Text:", chunk["text"])
