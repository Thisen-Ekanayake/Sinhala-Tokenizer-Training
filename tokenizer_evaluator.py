import os
import time
import json
import sentencepiece as spm
from pathlib import Path
from tqdm import tqdm

# === CONFIGURATION ===

# Path to the test file containing one normalized sentence per line
TEST_INPUT_FILE = ""  # Replace with your actual test file

# Path to the directory containing all trained tokenizers (each in its own subfolder)
MODELS_DIR = Path("")  # Use raw paths or forward slashes for Windows compatibility

# Directory to save evaluation results
RESULTS_DIR = Path("")
RESULTS_DIR.mkdir(exist_ok=True)  # Create if it doesn't exist


# === TOKENIZER EVALUATION FUNCTION ===

def evaluate_model_on_file(model_dir: Path, test_file: str):
    """
    Evaluates a single SentencePiece tokenizer on a given text file.

    Args:
        model_dir (Path): Directory containing the tokenizer model file (tokenizer.model)
        test_file (str): Path to the test input file

    Returns:
        dict: Dictionary containing evaluation metrics, or None if loading failed
    """
    model_name = model_dir.name
    model_path = model_dir / "tokenizer.model"

    try:
        # Load the SentencePiece model
        sp = spm.SentencePieceProcessor()
        sp.load(str(model_path))
    except Exception as e:
        print(f"Failed to load {model_name}: {e}")
        return None

    # Initialize counters for metrics
    total_tokens = 0
    total_lines = 0
    total_time = 0.0
    unk_count = 0
    total_pieces = 0
    total_characters = 0

    # Read and clean test lines
    with open(test_file, "r", encoding="utf-8") as fin:
        lines = [line.strip() for line in fin if line.strip()]

    # Evaluate tokenizer line by line
    for line in tqdm(lines, desc=f"Evaluating {model_name}", unit="lines"):
        start = time.perf_counter()
        pieces = sp.encode(line, out_type=str)
        elapsed = time.perf_counter() - start

        total_time += elapsed
        total_lines += 1
        total_tokens += len(pieces)
        unk_count += pieces.count("<unk>")
        total_pieces += len(pieces)
        total_characters += len(line)

    # Compute evaluation metrics
    avg_token_count = total_tokens / total_lines if total_lines else 0
    avg_time = total_time / total_lines if total_lines else 0
    unk_ratio = unk_count / total_pieces if total_pieces else 0
    compression_ratio = total_characters / total_tokens if total_tokens else 0

    # Build result dictionary
    result = {
        "model_name": model_name,
        "lines_tested": total_lines,
        "avg_token_count": round(avg_token_count, 3),
        "avg_time_sec_per_line": round(avg_time, 6),
        "unknown_token_ratio": round(unk_ratio, 6),
        "compression_ratio": round(compression_ratio, 4),
        "total_tokens": total_tokens,
        "total_characters": total_characters,
        "total_time_sec": round(total_time, 2)
    }

    # Save individual model result as JSON
    model_json_path = RESULTS_DIR / f"{model_name}.json"
    with open(model_json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"Saved {model_name}.json")
    return result


# === MAIN PIPELINE ===

def main():
    """
    Main function to evaluate all tokenizers in a directory and
    save their results in a summary JSON file.
    """
    all_results = []

    print(f"Loading models from: {MODELS_DIR}")
    print(f"Evaluating on: {TEST_INPUT_FILE}\n")

    # Iterate over all subdirectories (each containing a trained tokenizer)
    for model_dir in sorted(MODELS_DIR.iterdir()):
        if model_dir.is_dir():
            result = evaluate_model_on_file(model_dir, TEST_INPUT_FILE)
            if result:
                all_results.append(result)

    # === Sort results: First by model_type, then vocab size, then char coverage ===
    def sort_key(item):
        parts = item["model_name"].split("_")
        model_type = parts[0]             # 'unigram' or 'bpe'
        vocab_size = int(parts[1])        # 4000, 8000, etc.
        char_coverage = float(parts[2])   # 0.998, 1.0, etc.
        return (0 if model_type == "bpe" else 1, vocab_size, char_coverage)

    all_results.sort(key=sort_key)

    # === Save the master results file ===
    all_results_path = RESULTS_DIR / "all_results.json"
    with open(all_results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\nAll model results saved to: {all_results_path}")


# === RUN SCRIPT ===
if __name__ == "__main__":
    main()
