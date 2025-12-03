from embedding_excel_csv_converter_optimized import (
    convert_to_embeddings_optimized,
    get_checkpoint_info,
    clear_checkpoint
)

# Configuration
file_path = r"D:\questions.csv"
output_path = "embeddings.pkl"
checkpoint_path = f"{output_path}.checkpoint"

# Optional: Check if there's an existing checkpoint
checkpoint_info = get_checkpoint_info(checkpoint_path)
if checkpoint_info:
    print(f"Found existing checkpoint:")
    print(f"  - Items processed: {checkpoint_info['items_processed']}")
    print(f"  - Last index: {checkpoint_info['last_index']}")
    print(f"  - Will resume from this point\n")
else:
    print("No existing checkpoint found. Starting fresh.\n")

# Run the optimized conversion with batch processing and checkpointing
# Adjust batch_size and checkpoint_interval based on your needs:
# - batch_size: How often to show progress updates (default: 10)
# - checkpoint_interval: How often to save progress (default: 50)
# - resume: Whether to resume from checkpoint (default: True)

convert_to_embeddings_optimized(
    file_path=file_path,
    output_path=output_path,
    checkpoint_path=checkpoint_path,
    batch_size=10,           # Show progress every 10 items
    checkpoint_interval=50,  # Save checkpoint every 50 items
    resume=True              # Resume from checkpoint if it exists
)

# Optional: If you want to start fresh (ignore any existing checkpoint):
# clear_checkpoint(checkpoint_path)
# convert_to_embeddings_optimized(file_path, output_path, resume=False)
