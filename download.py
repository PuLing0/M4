from itertools import islice
from pathlib import Path

from datasets import Dataset, load_dataset

root = Path("/Users/sijuzheng/research/project/model_merging/datasets")
cache_dir = root / "hf_cache"
root.mkdir(parents=True, exist_ok=True)
cache_dir.mkdir(parents=True, exist_ok=True)

# 1. WikiText-2 test
print("Downloading WikiText-2 test...")
wikitext2 = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="test",
    cache_dir=str(cache_dir),
)
wikitext2.save_to_disk(str(root / "wikitext2_test"))

# 2. C4 validation subset
# 改这里即可：1000 或 5000
C4_N = 1000

print(f"Downloading C4 validation first {C4_N} examples...")
c4_stream = load_dataset(
    "allenai/c4",
    "en",
    split="validation",
    streaming=True,
    cache_dir=str(cache_dir),
)
c4_subset = Dataset.from_list(list(islice(c4_stream, C4_N)))
c4_subset.save_to_disk(str(root / f"c4_validation_{C4_N}"))

# 3. LAMBADA OpenAI
print("Downloading LAMBADA OpenAI...")
lambada = load_dataset(
    "EleutherAI/lambada_openai",
    split="test",
    cache_dir=str(cache_dir),
)
lambada.save_to_disk(str(root / "lambada_openai_test"))

print("\nDone. Saved datasets:")
for path in [
    root / "wikitext2_test",
    root / f"c4_validation_{C4_N}",
    root / "lambada_openai_test",
]:
    print(path)