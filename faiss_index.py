
import faiss
import numpy as np

# Step 1: Load saved embeddings
embeddings = np.load("embeddings.npy")

# Step 2: Get vector dimensions
dimension = embeddings.shape[1]

# Step 3: Create FAISS index
index = faiss.IndexFlatIP(dimension)

# Step 4: Normalize embeddings
faiss.normalize_L2(embeddings)

# Step 5: Add embeddings to FAISS
index.add(embeddings)

# Step 6: Save FAISS index
faiss.write_index(index, "faiss_index.bin")

# Step 7: Display information
print("FAISS index created successfully!")
print("Total vectors:", index.ntotal)
print("Vector dimensions:", dimension)
