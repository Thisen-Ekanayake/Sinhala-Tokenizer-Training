import os
import time
import sentencepiece as spm
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import platform
from tqdm import tqdm  # For progress bar visualization

# === System Specifications (add your system details for logging and benchmarking purposes) ===
# (optional)
SYSTEM_SPECS = {
    "OS": "",
    "Version": "",
    "Model": "",
    "CPU": "",
    "RAM": ""
}

# === Configuration Parameters ===
# Path to input corpus (plain text, one sentence per line, normalized)
input_file = "add_path_to_your_dataset_(in_.txt_format)"

# Define different configurations to explore
vocab_sizes = [4000, 8000, 16000, 32000, 48000, 64000]         # Vocabulary sizes
char_coverages = [0.9995, 0.998, 1.0]                          # Character coverage values
model_types = ["unigram", "bpe"]                               # Tokenizer model types

# Base directory to save trained models
base_output_dir = "trained_tokenizers"
os.makedirs(base_output_dir, exist_ok=True)

# Use all available CPU cores for parallel normalization
NUM_THREADS = os.cpu_count()

def train_tokenizer(model_type, vocab_size, char_coverage):
    """
    Trains a SentencePiece tokenizer with given configuration.
    Saves model and logs in a dedicated subdirectory.

    Args:
        model_type (str): 'unigram' or 'bpe'
        vocab_size (int): Size of the tokenizer vocabulary
        char_coverage (float): Character coverage for training

    Returns:
        str: Status message of the training job
    """
    # Create folder name based on configuration
    folder_name = f"{model_type}_{vocab_size}_{char_coverage}"
    output_dir = os.path.join(base_output_dir, folder_name)
    os.makedirs(output_dir, exist_ok=True)

    # Define prefix for model and vocab file outputs
    model_prefix = os.path.join(output_dir, folder_name)

    # Construct training command for SentencePiece
    command = (
        f"--input={input_file} "
        f"--model_prefix={model_prefix} "
        f"--vocab_size={vocab_size} "
        f"--model_type={model_type} "
        f"--character_coverage={char_coverage} "
        f"--train_extremely_large_corpus=true "
        f"--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
        f"--unk_surface=<unk>"
        f"--user_defined_symbols=[MASK] " # this is for BERT-style models
        f"--control_symbols=[MASK] " # this is for BERT-style models
    )

    start_time = time.time()
    try:
        # Start tokenizer training
        spm.SentencePieceTrainer.Train(command)
        duration = time.time() - start_time

        # Log training details to file
        log_path = os.path.join(output_dir, "log.txt")
        with open(log_path, "w", encoding="utf-8") as log_file:
            log_file.write(f"Date            : {datetime.now()}\n")
            log_file.write(f"Model type      : {model_type}\n")
            log_file.write(f"Vocab size      : {vocab_size}\n")
            log_file.write(f"Char coverage   : {char_coverage}\n")
            log_file.write(f"Training time   : {duration:.2f} seconds\n")
            log_file.write(f"Model file      : {folder_name}.model\n")
            log_file.write(f"Vocab file      : {folder_name}.vocab\n\n")

            # Log system specifications
            log_file.write("=== System Specs ===\n")
            for key, value in SYSTEM_SPECS.items():
                log_file.write(f"{key:<16}: {value}\n")
            log_file.write(f"Python version  : {platform.python_version()}\n")

        return f"Finished {folder_name} in {duration:.2f} seconds"

    except Exception as e:
        return f"Failed {folder_name}: {e}"

def main():
    """
    Main function to create training jobs and run them in parallel.
    Trains multiple tokenizer configurations using a thread pool.
    """
    # Generate all possible combinations of training configurations
    jobs = [
        (model_type, vocab_size, char_coverage)
        for model_type in model_types
        for vocab_size in vocab_sizes
        for char_coverage in char_coverages
    ]

    print(f"\nStarting parallel training with {NUM_THREADS} threads for {len(jobs)} models...\n")

    # Use ThreadPoolExecutor for parallel training
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = {executor.submit(train_tokenizer, *job): job for job in jobs}

        # Show progress bar using tqdm
        for future in tqdm(as_completed(futures), total=len(futures), desc="Training Progress"):
            result = future.result()
            print(result)

if __name__ == "__main__":
    main()
