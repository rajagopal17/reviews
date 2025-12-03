import pickle
import numpy as np
from sentence_transformers import SentenceTransformer


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)


# Load embeddings from pickle file
print("Loading embeddings from embeddings.pkl...")
with open('embeddings.pkl', 'rb') as f:
    embeddings_data = pickle.load(f)

print(f"Loaded {len(embeddings_data)} sentences with embeddings\n")

# Test query
query = "How to invest in stock market?"
print(f"Query: {query}\n")

# Load Nomic embedding model
print("Loading Nomic embedding model...")
model = SentenceTransformer('nomic-ai/nomic-embed-text-v1.5', trust_remote_code=True)

# Embed the query
print("Embedding query...")
query_embedding = model.encode(query, convert_to_numpy=True)

# Calculate cosine similarity with all stored embeddings
print("Calculating similarities...")
similarities = []

for item in embeddings_data:
    text = item['text']
    embedding = np.array(item['embedding'])
    similarity = cosine_similarity(query_embedding, embedding)
    similarities.append((text, similarity))

# Sort by similarity score (descending)
similarities.sort(key=lambda x: x[1], reverse=True)

# Display top 10 results
print("=" * 80)
print("TOP 10 SIMILAR SENTENCES:")
print("=" * 80)

for i, (sentence, score) in enumerate(similarities[:10], 1):
    print(f"\n{i}. Similarity Score: {score:.4f}")
    print(f"   Sentence: {sentence}")

print("\n" + "=" * 80)
print("\nTest completed successfully!")
