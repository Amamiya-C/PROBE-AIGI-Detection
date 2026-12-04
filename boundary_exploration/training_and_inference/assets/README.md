# Input assets

## Prompt list

`prompts/mscoco_val2014_10k.json` is the existing COCO-derived prompt subset used by this code. It contains 9,976 records with a `caption` field. Its name reflects the original approximate subset size. The prompt list is retained without text changes.

COCO source: https://cocodataset.org/ . Dataset terms: https://cocodataset.org/#terms-of-use . The code license does not replace the dataset's terms.

## Training embedding index

`prompts/mscoco_val2014_10k_prompt_embeds_index.json` retains 9,976 records:

```json
{
  "prompt": "A caption from the prompt list",
  "embedding_path": "../embeddings/coco/prompt_00000000.pt"
}
```

Relative paths resolve beside the index file. The complete training embedding cache is generated locally using `inference_scripts/sd3_prompt_preencode_batch.py`; it is not bundled in this repository.

## Validation embeddings

`val/prompt_00000000.pt` through `val/prompt_00000006.pt` are the existing seven SD3 validation inputs. Each file contains a prompt and positive/negative token and pooled embeddings. They are preserved byte-for-byte during repository cleanup and total approximately 36.5 MiB.

Use the same base model for preencoding and training, or regenerate validation inputs for a different base model. These files are inputs rather than fine-tuned model checkpoints or evaluation outputs.
