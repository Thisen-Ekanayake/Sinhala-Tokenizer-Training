import sentencepiece as spm

# Path to your trained tokenizer model
model_path = "trained_tokenizers/unigram_32000_0.9995/unigram_32000_0.9995.model"

# Load the tokenizer
sp = spm.SentencePieceProcessor()
sp.load(model_path)

# Print first 20 tokens with their IDs
print("First 20 tokens in vocabulary:\n")
print(f"{'ID':<6} {'Token':<20} {'Piece'}")
print("-" * 50)

for i in range(20):
    token = sp.id_to_piece(i)
    print(f"{i:<6} {repr(token):<20} {token}")

# Optional: Print vocabulary size
print(f"\nTotal vocabulary size: {sp.get_piece_size()}")

# Optional: Verify special tokens
print("\n=== Special Tokens ===")
print(f"PAD:   ID={sp.pad_id()}, Token={repr(sp.id_to_piece(sp.pad_id()))}")
print(f"UNK:   ID={sp.unk_id()}, Token={repr(sp.id_to_piece(sp.unk_id()))}")
print(f"BOS:   ID={sp.bos_id()}, Token={repr(sp.id_to_piece(sp.bos_id()))}")
print(f"EOS:   ID={sp.eos_id()}, Token={repr(sp.id_to_piece(sp.eos_id()))}")

# Check if MASK token exists
mask_id = sp.piece_to_id('[MASK]')
print(f"[MASK]: ID={mask_id}, Token={repr(sp.id_to_piece(mask_id))}")