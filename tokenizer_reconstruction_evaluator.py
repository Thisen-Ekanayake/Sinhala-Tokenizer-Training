import sentencepiece as spm
from difflib import SequenceMatcher
import os

def calculate_diff(original, reconstructed):
    """
    Calculates difference between original and reconstructed text.

    Returns:
        - Levenshtein distance ratio (1 - similarity ratio)
        - Absolute character count difference
    """
    matcher = SequenceMatcher(None, original, reconstructed)
    return 1 - matcher.ratio(), abs(len(original) - len(reconstructed))


def evaluate_tokenizer(
    tokenizer_path,
    test_data_path,
    output_path="reconstructed.txt"
):
    """
    Evaluates the fidelity of a SentencePiece tokenizer by reconstructing original text.

    Args:
        tokenizer_path (str): Path to the trained .model file
        test_data_path (str): Path to the normalized test data (one sentence per line)
        output_path (str): File to save the reconstructed text (default: reconstructed.txt)
    """
    # === Load the SentencePiece tokenizer ===
    sp = spm.SentencePieceProcessor()
    sp.load(tokenizer_path)

    # === Load test sentences ===
    with open(test_data_path, "r", encoding="utf-8") as f:
        original_lines = [line.strip() for line in f.readlines()]

    # === Initialize evaluation metrics ===
    total_diff_ratio = 0         # Sum of Levenshtein distance ratios
    total_char_diff = 0          # Sum of character-level differences
    changed_lines = 0            # Number of lines where reconstruction != original
    reconstructed_lines = []     # List to hold reconstructed lines

    # === Tokenize and reconstruct each line ===
    for orig_line in original_lines:
        tokens = sp.encode(orig_line, out_type=str)
        reconstructed = sp.decode(tokens)
        reconstructed_lines.append(reconstructed)

        diff_ratio, char_diff = calculate_diff(orig_line, reconstructed)
        total_diff_ratio += diff_ratio
        total_char_diff += char_diff
        if orig_line != reconstructed:
            changed_lines += 1

    # === Save reconstructed lines to output file ===
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(reconstructed_lines))

    # === Final metrics calculation ===
    total_lines = len(original_lines)
    avg_diff_ratio = total_diff_ratio / total_lines
    avg_char_diff = total_char_diff / total_lines

    # === Print evaluation summary ===
    print(f"Total lines: {total_lines}")
    print(f"Changed lines: {changed_lines} ({(changed_lines / total_lines) * 100:.2f}%)")
    print(f"Average Levenshtein distance ratio: {avg_diff_ratio:.4f}")
    print(f"Average character difference per line: {avg_char_diff:.2f}")
    print(f"Reconstructed file saved to: {os.path.abspath(output_path)}")


# === Run evaluation with your actual file paths ===
evaluate_tokenizer(
    tokenizer_path="", # Add the path of the tokenizer you wants to test from the generated tokenizers
    test_data_path="" # Add the path of the test dataset in .txt format
)
