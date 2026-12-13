
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import numpy as np
import json

# STEP 1: Read the PDF
reader = PdfReader("documents/Machine_Learning.pdf")

# STEP 2: Create chunks
chunk_size = 100
overlap = 20
step = chunk_size - overlap

all_chunks = []

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""
    words = text.split()

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            continue

        chunk_text = " ".join(chunk_words)

        chunk_data = {
            "chunk_id": len(all_chunks) + 1,
            "source": "Machine_Learning.pdf",
            "page": page_number,
            "chunk_index": (start // step) + 1,
            "text": chunk_text
        }

        all_chunks.append(chunk_data)

# STEP 3: Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# STEP 4: Extract text from all chunks
chunk_texts = [chunk["text"] for chunk in all_chunks]

# STEP 5: Generate embeddings
embeddings = model.encode(
    chunk_texts,
    convert_to_numpy=True,
    show_progress_bar=True
)

# STEP 6: Save embeddings
np.save("embeddings.npy", embeddings)

# STEP 7: Save chunk metadata and text
with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(all_chunks, file, indent=4, ensure_ascii=False)

# STEP 8: Display results
print("\nEmbedding generation completed!")
print("Total chunks:", len(all_chunks))
print("Embedding shape:", embeddings.shape)
print("Embeddings saved to embeddings.npy")
print("Chunk information saved to chunks.json")
