import pandas as pd
import ollama
import pickle
import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import time


def convert_to_embeddings_optimized(
    file_path: str,
    output_path: str = "embeddings.pkl",
    checkpoint_path: Optional[str] = None,
    batch_size: int = 10,
    checkpoint_interval: int = 50,
    resume: bool = True
) -> str:
    """
    Convert Excel/CSV file to embeddings using Nomic via Ollama with batch processing and progress saving.

    Args:
        file_path: Path to the input Excel or CSV file
        output_path: Path where final embeddings will be stored (default: embeddings.pkl)
        checkpoint_path: Path for checkpoint file (default: {output_path}.checkpoint)
        batch_size: Number of items to process before showing progress (default: 10)
        checkpoint_interval: Save checkpoint after this many items (default: 50)
        resume: Whether to resume from checkpoint if it exists (default: True)

    Returns:
        Success message string
    """

    # Setup checkpoint path
    if checkpoint_path is None:
        checkpoint_path = f"{output_path}.checkpoint"

    # Step 1: Read file into dataframe
    print(f"Reading file: {file_path}")
    file_extension = os.path.splitext(file_path)[1].lower()

    if file_extension == '.csv':
        df = pd.read_csv(file_path)
    elif file_extension in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_extension}. Use .csv, .xlsx, or .xls")

    print(f"Loaded dataframe with shape: {df.shape}")

    # Step 2: Convert dataframe to list of strings
    data_list = []
    for idx, row in df.iterrows():
        row_str = " | ".join([f"{col}: {val}" for col, val in row.items()])
        data_list.append(row_str)

    print(f"Converted to {len(data_list)} text items")

    # Step 3: Check for existing checkpoint and resume if requested
    embeddings_data = []
    start_index = 0

    if resume and os.path.exists(checkpoint_path):
        print(f"\nCheckpoint found at: {checkpoint_path}")
        try:
            with open(checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
                embeddings_data = checkpoint_data.get('embeddings', [])
                start_index = checkpoint_data.get('last_index', 0) + 1

            print(f"Resuming from index {start_index} ({len(embeddings_data)} items already processed)")
        except Exception as e:
            print(f"Warning: Could not load checkpoint ({e}). Starting from beginning.")
            embeddings_data = []
            start_index = 0
    else:
        print("\nStarting fresh (no checkpoint or resume disabled)")

    # Step 4: Generate embeddings with batch processing and checkpointing
    print(f"\nGenerating embeddings using Nomic model...")
    print(f"Configuration: batch_size={batch_size}, checkpoint_interval={checkpoint_interval}")
    print("-" * 60)

    total_items = len(data_list)
    items_processed = start_index
    batch_start_time = time.time()

    for i in range(start_index, total_items):
        text = data_list[i]

        try:
            # Generate embedding using Ollama with Nomic model
            response = ollama.embeddings(
                model='nomic-embed-text',
                prompt=text
            )

            embeddings_data.append({
                'text': text,
                'embedding': response['embedding'],
                'index': i
            })

            items_processed += 1

            # Show progress at batch intervals
            if (i + 1) % batch_size == 0 or (i + 1) == total_items:
                elapsed = time.time() - batch_start_time
                items_in_batch = min(batch_size, (i + 1) - (items_processed - 1) + batch_size - 1)
                rate = items_in_batch / elapsed if elapsed > 0 else 0
                remaining = total_items - (i + 1)
                eta = remaining / rate if rate > 0 else 0

                progress_pct = ((i + 1) / total_items) * 100
                print(f"Progress: {i+1}/{total_items} ({progress_pct:.1f}%) | "
                      f"Rate: {rate:.2f} items/sec | "
                      f"ETA: {eta:.1f}s")

                batch_start_time = time.time()

            # Save checkpoint at checkpoint intervals
            if (i + 1) % checkpoint_interval == 0:
                _save_checkpoint(checkpoint_path, embeddings_data, i)
                print(f"  → Checkpoint saved ({i+1} items)")

        except Exception as e:
            print(f"\n✗ Error processing item {i}: {e}")
            print(f"  Saving checkpoint before exit...")
            _save_checkpoint(checkpoint_path, embeddings_data, i - 1)
            raise

    print("-" * 60)
    print(f"Completed: Generated embeddings for {len(embeddings_data)} items")

    # Step 5: Store final embeddings
    print(f"\nStoring final embeddings to: {output_path}")
    with open(output_path, 'wb') as f:
        pickle.dump(embeddings_data, f)

    # Step 6: Clean up checkpoint file
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"Checkpoint file removed: {checkpoint_path}")

    # Return success message
    success_msg = f"\n{'='*60}\n" \
                  f"✓ Embeddings successfully created and stored!\n" \
                  f"{'='*60}\n" \
                  f"  Input file: {file_path}\n" \
                  f"  Items processed: {len(embeddings_data)}\n" \
                  f"  Output file: {output_path}\n" \
                  f"  Embedding dimensions: {len(embeddings_data[0]['embedding'])}\n" \
                  f"{'='*60}"

    print(success_msg)
    return success_msg


def _save_checkpoint(checkpoint_path: str, embeddings_data: List[Dict], last_index: int):
    """Save checkpoint data to file."""
    checkpoint_data = {
        'embeddings': embeddings_data,
        'last_index': last_index,
        'timestamp': time.time()
    }

    # Save to temporary file first, then rename (atomic operation)
    temp_path = f"{checkpoint_path}.tmp"
    with open(temp_path, 'wb') as f:
        pickle.dump(checkpoint_data, f)

    # Replace old checkpoint with new one
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    os.rename(temp_path, checkpoint_path)


def get_checkpoint_info(checkpoint_path: str) -> Optional[Dict[str, Any]]:
    """
    Get information about an existing checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        Dictionary with checkpoint info or None if checkpoint doesn't exist
    """
    if not os.path.exists(checkpoint_path):
        return None

    try:
        with open(checkpoint_path, 'rb') as f:
            checkpoint_data = pickle.load(f)

        return {
            'items_processed': len(checkpoint_data.get('embeddings', [])),
            'last_index': checkpoint_data.get('last_index', -1),
            'timestamp': checkpoint_data.get('timestamp', None),
            'checkpoint_path': checkpoint_path
        }
    except Exception as e:
        return {'error': str(e)}


def clear_checkpoint(checkpoint_path: str) -> bool:
    """
    Clear an existing checkpoint file.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        True if checkpoint was removed, False otherwise
    """
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        return True
    return False


# Example usage
if __name__ == "__main__":
    # Example 1: Basic usage with defaults
    # convert_to_embeddings_optimized("data.csv", "embeddings.pkl")

    # Example 2: Custom batch size and checkpoint interval
    # convert_to_embeddings_optimized(
    #     "data.csv",
    #     "embeddings.pkl",
    #     batch_size=20,
    #     checkpoint_interval=100
    # )

    # Example 3: Check checkpoint status
    # info = get_checkpoint_info("embeddings.pkl.checkpoint")
    # if info:
    #     print(f"Checkpoint found: {info}")

    # Example 4: Clear checkpoint and start fresh
    # clear_checkpoint("embeddings.pkl.checkpoint")
    # convert_to_embeddings_optimized("data.csv", "embeddings.pkl", resume=False)

    pass
