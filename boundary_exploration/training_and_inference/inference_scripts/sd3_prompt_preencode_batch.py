import os
import json
import argparse
from typing import List, Dict

import torch
from diffusers import StableDiffusion3Pipeline



def encode_prompt(pipe: StableDiffusion3Pipeline, prompt: str, device: str, dtype: torch.dtype):
    with torch.no_grad():
        result = pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            prompt_3=prompt,
            negative_prompt="",
            negative_prompt_2="",
            negative_prompt_3="",
            device=device,
            do_classifier_free_guidance=True,
        )

    if isinstance(result, (list, tuple)) and len(result) == 4:
        prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds = result
    elif isinstance(result, (list, tuple)) and len(result) == 2:
        prompt_embeds, negative_prompt_embeds = result
        pooled_prompt_embeds, negative_pooled_prompt_embeds = None, None
    else:
        prompt_embeds, negative_prompt_embeds = result
        pooled_prompt_embeds, negative_pooled_prompt_embeds = None, None

    payload = {
        "prompt": prompt,
        "prompt_embeds": prompt_embeds.detach().cpu(),
        "negative_prompt_embeds": negative_prompt_embeds.detach().cpu(),
        "pooled_prompt_embeds": None if pooled_prompt_embeds is None else pooled_prompt_embeds.detach().cpu(),
        "negative_pooled_prompt_embeds": None if negative_pooled_prompt_embeds is None else negative_pooled_prompt_embeds.detach().cpu(),
    }
    return payload


def main():
    parser = argparse.ArgumentParser(description="Pre-encode SD3 prompts for training or validation")
    parser.add_argument("--model_path", default="stabilityai/stable-diffusion-3.5-medium")
    parser.add_argument("--input_json", default=None, help="Optional JSON list of prompt dictionaries")
    parser.add_argument("--caption_key", default="caption")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--output_json", default=None, help="Optional output embedding index")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    args = parser.parse_args()

    work_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if args.input_json:
        with open(args.input_json, encoding="utf-8") as f:
            records = json.load(f)
        prompts = [item[args.caption_key] for item in records]
        output_dir = args.output_dir or os.path.join(work_dir, "assets", "embeddings", "coco")
    else:
        prompts = ['a cat.', 'a dog', 'a horse.', 'a woman.', 'a house.', 'A cute puppy.', 'A white house.']
        output_dir = args.output_dir or os.path.join(work_dir, "assets", "val")
    end = len(prompts) if args.end == -1 else args.end
    if not 0 <= args.start <= end <= len(prompts):
        parser.error("Expected 0 <= start <= end <= number of prompts")
    prompts = prompts[args.start:end]
    output_dir = os.path.abspath(os.path.expanduser(output_dir))
    os.makedirs(output_dir, exist_ok=True)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16 if args.dtype == "fp16" else torch.float32

    pipe = StableDiffusion3Pipeline.from_pretrained(args.model_path, torch_dtype=dtype).to(args.device)
    results: List[Dict[str, str]] = []
    for idx, prompt in enumerate(prompts, start=args.start):
        payload = encode_prompt(pipe, prompt, args.device, dtype)
        embed_path = os.path.join(output_dir, f"prompt_{idx:08d}.pt")
        torch.save(payload, embed_path)
        results.append({"prompt": prompt, "embedding_path": embed_path})
        if (idx + 1) % 100 == 0:
            print(f"Encoded {idx + 1} prompts")

    if args.output_json:
        index_path = os.path.abspath(os.path.expanduser(args.output_json))
        index_dir = os.path.dirname(index_path)
        os.makedirs(index_dir, exist_ok=True)
        for item in results:
            item["embedding_path"] = os.path.relpath(item["embedding_path"], index_dir)
        with open(index_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"Saved {len(results)} prompts to {index_path}")


if __name__ == "__main__":
    main()
