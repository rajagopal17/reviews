# Similarity Search with LLM Answer Generation

This program performs semantic similarity search using Nomic embeddings and generates answers using Ollama's GPT-OSS:120B-Cloud model.

## Features

1. **Semantic Search**: Finds the top 10 most similar sentences to your query using cosine similarity
2. **Nomic Embeddings**: Uses `nomic-ai/nomic-embed-text-v1.5` for high-quality embeddings
3. **LLM Answer Generation**: Generates contextual answers using retrieved sentences with Ollama's GPT-OSS:120B-Cloud model

## Requirements

Install the required packages:

```bash
pip install -r requirements.txt
```

Required packages:
- sentence-transformers
- numpy
- ollama
- einops

## Prerequisites

1. **Embeddings File**: You need an `embeddings.pkl` file in the same directory containing:
   - A list of dictionaries with `'text'` and `'embedding'` keys
   - Example structure: `[{'text': 'sentence1', 'embedding': [...]}, ...]`

2. **Ollama Setup**:
   - Install and run Ollama
   - Pull the GPT-OSS:120B-Cloud model:
     ```bash
     ollama pull gpt-oss:120b-cloud
     ollama serve
     ```

## Usage

Run the main program:

```bash
python similarity_search.py
```

The program will:
1. Load embeddings from `embeddings.pkl`
2. Prompt you to enter a query
3. Find the 10 most similar sentences using cosine similarity
4. Display the similar sentences with their similarity scores
5. Generate a comprehensive answer using the LLM with the similar sentences as context

## Example Output

```
Enter your query: How to invest in stock market?

TOP 10 SIMILAR SENTENCES:
================================================================================

1. Similarity Score: 0.8047
   Sentence: How do I invest in stock market?

2. Similarity Score: 0.7969
   Sentence: What are the best ways to invest in stocks?

...

GENERATING ANSWER USING GPT-OSS:120B-CLOUD...
================================================================================

ANSWER:
--------------------------------------------------------------------------------
[AI-generated answer based on the context from similar sentences]
--------------------------------------------------------------------------------
```

## How It Works

1. **Query Embedding**: Your query is embedded using the Nomic embedding model
2. **Similarity Calculation**: Cosine similarity is computed between your query embedding and all stored embeddings
3. **Top-K Retrieval**: The top 10 most similar sentences are retrieved
4. **Answer Generation**: The similar sentences are used as context for the LLM to generate a comprehensive answer

## Testing

To test just the similarity search without the LLM:

```bash
python test_search.py
```

This will run a predefined query and show the top 10 similar sentences.

## Files

- `similarity_search.py`: Main program with both similarity search and LLM answer generation
- `test_search.py`: Test script for similarity search functionality only
- `requirements.txt`: Python package dependencies
- `embeddings.pkl`: Your embeddings database (required, not included)
- `check_embeddings.py`: Utility to inspect embeddings.pkl structure
