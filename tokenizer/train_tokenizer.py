"""
BPE Tokenizer Training Module

Trains a Byte-Pair Encoding (BPE) tokenizer using Hugging Face `tokenizers` library.

TOKENIZER COMPARISON:
====================
1. BPE (Byte Pair Encoding) [This implementation]
   - Pros: Fast, low memory, handles out-of-vocab well, standard for modern LLMs (GPT-2/3)
   - Cons: Slightly larger vocab for same compression, WordPiece-like byte merging
   - Best for: General-purpose language models, multilingual models
   - Models: GPT-2, GPT-3, LLaMA, Falcon, Mistral

2. SentencePiece (Unigram/BPE)
   - Pros: Language-agnostic, no pre-tokenization needed, handles CJK well
   - Cons: Slower training, more complex implementation
   - Best for: Multilingual, CJK-heavy, intent-agnostic tokenization
   - Models: BERT, XLNet, T5, mT5, mBART

3. tiktoken (GPT's proprietary tokenizer)
   - Pros: Exact match with OpenAI models, optimized encoding/decoding
   - Cons: Limited to OpenAI's vocab, not trainable on custom data
   - Best for: Compatibility with OpenAI APIs
   - Models: GPT-3.5, GPT-4

VOCAB SIZE GUIDANCE:
====================
- 8K-16K: Minimal models (mobile deployments, memory-constrained)
- 32K: Small models (6B-13B params), good compression-speed tradeoff
- 50K: Medium models (13B-70B params), common baseline
- 100K: Large multilingual models, handles more languages natively
- 250K+: Specialized/multilingual with many scripts

NORMALIZERS TRADE-OFF:
======================
- NFKC Normalization + Lowercase:
  * Pro: Better compression, handles Unicode variants (é vs e+ accent)
  * Con: Loses case information, may lose semantic distinctions
- ByteLevel only:
  * Pro: Preserves all information, reversible, handles any bytes
  * Con: Larger context needed for equivalent performance
"""

import json
import logging
from pathlib import Path
from typing import Optional, Generator, List
from collections import Counter
import statistics

import tokenizers
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC, Lowercase, Sequence as NormSequence
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import ByteLevel as ByteLevelProcessor
from tokenizers.trainers import BpeTrainer


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def compute_compression_ratio(text: str, tokenizer: Tokenizer) -> float:
    """
    Compute compression ratio: ratio of characters to tokens.
    
    Higher ratio = better compression. For English, typically 3.5-4.5 chars/token.
    
    Args:
        text: Text sample to evaluate
        tokenizer: Trained tokenizer instance
        
    Returns:
        Average characters per token (compression ratio)
    """
    encoding = tokenizer.encode(text)
    num_tokens = len(encoding.tokens)
    num_chars = len(text)
    
    if num_tokens == 0:
        return 0.0
    
    ratio = num_chars / num_tokens
    return ratio


def _read_jsonl_texts(file_path: Path, batch_size: int = 1000) -> Generator[str, None, None]:
    """
    Read text field from JSONL file, yielding batches for efficiency.
    
    Args:
        file_path: Path to .jsonl file
        batch_size: Number of texts to accumulate before yielding
        
    Yields:
        Batch of concatenated text strings
    """
    batch = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and 'text' in obj:
                        batch.append(obj['text'])
                        if len(batch) >= batch_size:
                            yield '\n'.join(batch)
                            batch = []
                except json.JSONDecodeError:
                    logger.warning(f"Skipping malformed JSON line in {file_path}")
                    continue
        
        # Yield remaining batch
        if batch:
            yield '\n'.join(batch)
    except IOError as e:
        logger.error(f"Error reading {file_path}: {e}")


def _read_txt_texts(file_path: Path, batch_size: int = 1000) -> Generator[str, None, None]:
    """
    Read plain text file, yielding batches for efficiency.
    
    Args:
        file_path: Path to .txt file
        batch_size: Number of lines to accumulate before yielding
        
    Yields:
        Batch of concatenated text strings
    """
    batch = []
    try:
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if line:
                    batch.append(line)
                    if len(batch) >= batch_size:
                        yield '\n'.join(batch)
                        batch = []
        
        # Yield remaining batch
        if batch:
            yield '\n'.join(batch)
    except IOError as e:
        logger.error(f"Error reading {file_path}: {e}")


def _create_training_iterator(
    data_dir: str,
    batch_size: int = 1000
) -> Generator[str, None, None]:
    """
    Create an iterator over all text files in data_dir.
    
    Supports both .jsonl (with "text" field) and .txt files.
    
    Args:
        data_dir: Directory containing data files
        batch_size: Batch size for yielding
        
    Yields:
        Text batches for tokenizer training
    """
    data_path = Path(data_dir)
    
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    files = list(data_path.glob('*.jsonl')) + list(data_path.glob('*.txt'))
    
    if not files:
        raise FileNotFoundError(f"No .jsonl or .txt files found in {data_dir}")
    
    logger.info(f"Found {len(files)} data files in {data_dir}")
    
    for file_path in sorted(files):
        logger.info(f"Processing {file_path.name}")
        if file_path.suffix == '.jsonl':
            yield from _read_jsonl_texts(file_path, batch_size)
        elif file_path.suffix == '.txt':
            yield from _read_txt_texts(file_path, batch_size)


def train_bpe_tokenizer(
    data_dir: str,
    vocab_size: int = 32000,
    output_path: str = "tokenizer.json",
    min_frequency: int = 2,
    special_tokens: Optional[List[str]] = None,
) -> Tokenizer:
    """
    Train a BPE tokenizer on a corpus of text.
    
    Args:
        data_dir: Directory containing .txt or .jsonl (with "text" field) files
        vocab_size: Target vocabulary size (default: 32K)
        output_path: Path to save trained tokenizer.json
        min_frequency: Minimum token frequency to include in vocab
        special_tokens: List of special tokens (default: [<|pad|>, <|unk|>, <|bos|>, <|eos|>])
        
    Returns:
        Trained tokenizers.Tokenizer instance
        
    Raises:
        FileNotFoundError: If data_dir doesn't exist or contains no data files
        Exception: If training fails
    """
    # Default special tokens
    if special_tokens is None:
        special_tokens = ["<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>"]
    
    logger.info(f"Training BPE tokenizer with vocab_size={vocab_size}")
    logger.info(f"Special tokens: {special_tokens}")
    
    # Step 1: Create tokenizer with BPE model
    tokenizer = Tokenizer(BPE())
    
    # Step 2: Set pre-tokenization to ByteLevel
    # add_prefix_space=False means spaces are not replaced with special prefix
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    
    # Step 3: Set normalizers - NFKC + Lowercase
    # NFKC: Normalize Unicode (é -> e + accent combining)
    # Lowercase: Convert all to lowercase
    # Remove if you want to preserve case information
    tokenizer.normalizer = NormSequence([
        NFKC(),
        Lowercase(),
    ])
    
    # Step 4: Create trainer with special tokens
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=special_tokens,
        show_progress=True,
    )
    
    # Step 5: Create training iterator
    training_data = _create_training_iterator(data_dir)
    
    # Step 6: Train tokenizer
    logger.info("Starting tokenizer training...")
    tokenizer.train_from_iterator(training_data, trainer)
    
    # Step 7: Set post-processor to add BOS/EOS tokens
    tokenizer.post_processor = ByteLevelProcessor()
    
    # Step 8: Save tokenizer
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_file))
    logger.info(f"Tokenizer saved to {output_path}")
    
    # Step 9: Print statistics
    print_tokenizer_stats(tokenizer, output_path)
    
    return tokenizer


def print_tokenizer_stats(tokenizer: Tokenizer, output_path: str) -> None:
    """
    Print tokenizer statistics: vocab size, compression ratio, token distribution.
    
    Args:
        tokenizer: Trained tokenizer instance
        output_path: Path to saved tokenizer file
    """
    # Get vocab size
    vocab_size = len(tokenizer.get_vocab())
    print(f"\n{'='*60}")
    print(f"Tokenizer Training Complete")
    print(f"{'='*60}")
    print(f"Vocabulary Size: {vocab_size:,}")
    
    # Estimate compression ratio on sample text
    sample_text = (
        "This is a sample sentence to estimate compression ratio. "
        "The tokenizer should efficiently encode English text. "
        "Higher compression means fewer tokens per word, which is better. "
    )
    compression = compute_compression_ratio(sample_text, tokenizer)
    print(f"Compression Ratio (sample): {compression:.2f} chars/token")
    
    # File size
    try:
        file_size = Path(output_path).stat().st_size / (1024 * 1024)
        print(f"Tokenizer File Size: {file_size:.2f} MB")
    except FileNotFoundError:
        pass
    
    # Show some tokens from vocab
    vocab = tokenizer.get_vocab()
    sample_tokens = list(vocab.items())[:20]
    print(f"\nSample Tokens (first 20):")
    for token, idx in sample_tokens:
        print(f"  [{idx:5d}] {repr(token)}")
    
    print(f"{'='*60}\n")


def tokenize_text(tokenizer: Tokenizer, text: str) -> List[str]:
    """
    Tokenize text with the trained tokenizer.
    
    Args:
        tokenizer: Trained tokenizer instance
        text: Text to tokenize
        
    Returns:
        List of token strings
    """
    encoding = tokenizer.encode(text)
    return encoding.tokens


def decode_tokens(tokenizer: Tokenizer, tokens: List[int]) -> str:
    """
    Decode token IDs back to text.
    
    Args:
        tokenizer: Trained tokenizer instance
        tokens: List of token IDs
        
    Returns:
        Decoded text string
    """
    return tokenizer.decode(tokens)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python train_tokenizer.py <data_dir> [vocab_size] [output_path]")
        print("\nExample:")
        print("  python train_tokenizer.py ./data 32000 tokenizer.json")
        sys.exit(1)
    
    data_dir = sys.argv[1]
    vocab_size = int(sys.argv[2]) if len(sys.argv) > 2 else 32000
    output_path = sys.argv[3] if len(sys.argv) > 3 else "tokenizer.json"
    
    # Train tokenizer
    tokenizer = train_bpe_tokenizer(
        data_dir=data_dir,
        vocab_size=vocab_size,
        output_path=output_path,
    )
    
    # Example: tokenize some text
    test_text = "Hello, this is a test sentence for the BPE tokenizer training!"
    tokens = tokenize_text(tokenizer, test_text)
    print(f"Test text: {test_text}")
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"Decoded: {decode_tokens(tokenizer, tokenizer.encode(test_text).ids)}")
