import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama


def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    return dot_product / (norm_vec1 * norm_vec2)


def find_similar_sentences(query, embeddings_data, top_k=10):
    """
    Find top_k most similar sentences to the query.

    Args:
        query: User query string
        embeddings_data: List of dictionaries with 'text' and 'embedding' keys
        top_k: Number of similar sentences to return

    Returns:
        List of tuples (sentence, similarity_score)
    """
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

    # Return top_k results
    return similarities[:top_k]


def generate_answer_with_context(query, similar_sentences):
    """
    Generate an answer using Ollama's gpt-oss:120b-cloud model with context from similar sentences.

    Args:
        query: User's question
        similar_sentences: List of tuples (sentence, similarity_score)

    Returns:
        Generated answer string
    """
    print("\n" + "=" * 80)
    print("GENERATING ANSWER USING GPT-OSS:120B-CLOUD...")
    print("=" * 80 + "\n")

    # Prepare context from similar sentences
    context = "\n".join([f"- {sentence}" for sentence, _ in similar_sentences])

    # Create prompt with context
    prompt = f"""Based on the following context, please answer the user's question.

Context:
{context}

Question: {query}

Answer:"""

    try:
        # Call Ollama API with gpt-oss:120b-cloud model
        response = ollama.chat(
            model='gpt-oss:120b-cloud',
            messages=[
                {
                    'role': 'user',
                    'content': prompt
                }
            ]
        )

        answer = response['message']['content']
        return answer

    except Exception as e:
        return f"Error generating answer: {e}\nPlease ensure Ollama is running and gpt-oss:120b-cloud model is installed."


def main():
    # Load embeddings from pickle file
    print("Loading embeddings from embeddings.pkl...")
    try:
        with open('embeddings.pkl', 'rb') as f:
            embeddings_data = pickle.load(f)

        print(f"Loaded {len(embeddings_data)} sentences with embeddings\n")
    except FileNotFoundError:
        print("Error: embeddings.pkl file not found!")
        print("Please ensure the file exists in the current directory.")
        return
    except Exception as e:
        print(f"Error loading embeddings: {e}")
        return

    # Get user query
    query = input("Enter your query: ").strip()

    if not query:
        print("Error: Query cannot be empty!")
        return

    print(f"\nSearching for similar sentences to: '{query}'\n")

    # Find similar sentences
    results = find_similar_sentences(query, embeddings_data, top_k=10)

    # Display results
    print("=" * 80)
    print("TOP 10 SIMILAR SENTENCES:")
    print("=" * 80)

    for i, (sentence, score) in enumerate(results, 1):
        print(f"\n{i}. Similarity Score: {score:.4f}")
        print(f"   Sentence: {sentence}")

    print("\n" + "=" * 80)

    # Generate answer using LLM with context
    answer = generate_answer_with_context(query, results)

    print("\nANSWER:")
    print("-" * 80)
    print(answer)
    print("-" * 80)


if __name__ == "__main__":
    main()
