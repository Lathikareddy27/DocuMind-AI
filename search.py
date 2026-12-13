
import faiss
import json
from sentence_transformers import SentenceTransformer

# --------------------------------
# STEP 1: Load the embedding model
# --------------------------------

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")


# --------------------------------
# STEP 2: Load FAISS index
# --------------------------------

index = faiss.read_index("faiss_index.bin")

print("FAISS index loaded successfully!")


# --------------------------------
# STEP 3: Load chunk information
# --------------------------------

with open("chunks.json", "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("Document information loaded successfully!")


# --------------------------------
# STEP 4: Ask the user for a question
# --------------------------------

query = input("\nEnter your question: ")


# --------------------------------
# STEP 5: Convert question into embedding
# --------------------------------

query_embedding = model.encode(
    [query],
    convert_to_numpy=True
)


# --------------------------------
# STEP 6: Normalize the query embedding
# --------------------------------

faiss.normalize_L2(query_embedding)


# --------------------------------
# STEP 7: Search using FAISS
# --------------------------------

top_k = 3

scores, indices = index.search(query_embedding, top_k)


# --------------------------------
# STEP 8: Display search results
# --------------------------------

print("\n===================================")
print("       SEMANTIC SEARCH RESULTS")
print("===================================")

print("\nYour question:", query)

for rank, idx in enumerate(indices[0], start=1):

    if idx == -1:
        continue

    print("\n-----------------------------------")
    print("Result:", rank)

    print("Similarity score:", round(float(scores[0][rank - 1]), 4))

    print("Source:", chunks[idx]["source"])

    print("Page:", chunks[idx]["page"])

    print("\nRelevant text:")

    print(chunks[idx]["text"])

print("\n===================================")
print("          SEARCH COMPLETED")
print("===================================")
