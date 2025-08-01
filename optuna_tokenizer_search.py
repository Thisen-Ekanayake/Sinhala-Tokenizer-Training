import os
import json
import time
import platform
import sentencepiece as spm
import optuna
from datetime import datetime
from tqdm import tqdm

# === Add your system Information (for logging purposes) ===
SYSTEM_SPECS = {
    "OS": "",
    "Version": "",
    "Model": "",
    "CPU": "",
    "RAM": ""
}

# === Configuration ===
input_file = "" # Add path of training dataset (dataset should be in .txt format)
base_output_dir = "optuna_tokenizers" # Where models will be saved
os.makedirs(base_output_dir, exist_ok=True)

# === Dummy Evaluation Function (Replace with real test cases or BLEU/perplexity) ===
def evaluate_tokenizer(model_path, test_file=""): # Add path of the test dataset (dataset should be in .txt format) 
    """
    Load tokenizer and evaluate on test data using average token count and <unk> ratio.
    """
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)

    total_tokens, total_lines, unk_tokens = 0, 0, 0

    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            pieces = sp.encode(line, out_type=int)
            total_tokens += len(pieces)
            unk_tokens += pieces.count(1)  # 1 is <unk> token
            total_lines += 1

    avg_token_count = total_tokens / total_lines
    unk_ratio = unk_tokens / total_tokens

    return {
        "avg_token_count": avg_token_count,
        "unk_ratio": unk_ratio
    }

# === Tokenizer Trainer ===
def train_tokenizer(model_type, vocab_size, char_coverage, output_dir):
    """
    Train a SentencePiece tokenizer with the specified configuration.
    """
    model_prefix = os.path.join(output_dir, "tokenizer")
    command = (
        f"--input={input_file} "
        f"--model_prefix={model_prefix} "
        f"--vocab_size={vocab_size} "
        f"--model_type={model_type} "
        f"--character_coverage={char_coverage} "
        f"--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
        f"--unk_surface=<unk>"
    )

    try:
        start_time = time.time()
        spm.SentencePieceTrainer.Train(command)
        duration = time.time() - start_time

        # Save training log
        with open(os.path.join(output_dir, "log.txt"), "w", encoding="utf-8") as log_file:
            log_file.write(f"Date: {datetime.now()}\n")
            log_file.write(f"Model: {model_type}, Vocab: {vocab_size}, CharCov: {char_coverage}\n")
            log_file.write(f"Training time: {duration:.2f}s\n")
            for key, val in SYSTEM_SPECS.items():
                log_file.write(f"{key}: {val}\n")
            log_file.write(f"Python version: {platform.python_version()}\n")

        return True
    except Exception as e:
        print(f"Training failed: {e}")
        return False

# === Optuna Optimization Objective ===
def objective(trial):
    """
    Objective function for Optuna to minimize average token count while avoiding <unk> tokens.
    """
    model_type = trial.suggest_categorical("model_type", ["unigram", "bpe"])
    vocab_size = trial.suggest_categorical("vocab_size", [4000, 8000, 16000, 32000, 48000, 64000])
    char_coverage = trial.suggest_categorical("char_coverage", [0.998, 0.9995, 1.0])

    folder_name = f"{model_type}_{vocab_size}_{char_coverage}"
    output_dir = os.path.join(base_output_dir, folder_name)
    model_path = os.path.join(output_dir, "tokenizer.model")
    eval_path = os.path.join(output_dir, "evaluation.json")

    # === Skip retraining if model already exists ===
    if os.path.exists(eval_path):
        with open(eval_path, "r") as f:
            result = json.load(f)
        if result["unk_ratio"] > 0:
            return float("inf")
        return result["avg_token_count"]

    os.makedirs(output_dir, exist_ok=True)

    # === Train tokenizer ===
    success = train_tokenizer(model_type, vocab_size, char_coverage, output_dir)
    if not success:
        return float("inf")

    # === Evaluate tokenizer ===
    result = evaluate_tokenizer(model_path)
    with open(eval_path, "w") as f:
        json.dump(result, f, indent=2)

    # === Return score to Optuna ===
    if result["unk_ratio"] > 0:
        return float("inf")  # Penalize unknown tokens heavily
    return result["avg_token_count"]  # Lower avg token count is better

# === Run Optuna Hyperparameter Search ===
if __name__ == "__main__":
    num_threads = os.cpu_count()
    print(f"\nUsing {num_threads} threads for parallel trial optimization...\n")

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=50, n_jobs=num_threads)

    print("\nBest Tokenizer Config Found:")
    print(study.best_params)
    print(f"Score (Avg Token Count): {study.best_value:.3f}")
