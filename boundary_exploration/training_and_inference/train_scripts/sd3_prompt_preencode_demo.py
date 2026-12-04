import os
import argparse
import torch
from diffusers import StableDiffusion3Pipeline, FlowMatchEulerDiscreteScheduler


def save_prompt_embeds(model_path, prompt, output_path, device="cuda", dtype=torch.bfloat16):
    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
    ).to(device)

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

    print(payload.values())
    torch.save(payload, output_path)
    print(f"Saved prompt embeds to: {output_path}")


def generate_with_preencoded(model_path, embeds_path, output_image, device="cuda", dtype=torch.bfloat16,
                             num_steps=40, guidance_scale=4.5):
    payload = torch.load(embeds_path, map_location="cpu")
    prompt_embeds = payload["prompt_embeds"].to(device, dtype=dtype)
    negative_prompt_embeds = payload["negative_prompt_embeds"].to(device, dtype=dtype)
    pooled_prompt_embeds = payload["pooled_prompt_embeds"]
    negative_pooled_prompt_embeds = payload["negative_pooled_prompt_embeds"]
    if pooled_prompt_embeds is not None:
        pooled_prompt_embeds = pooled_prompt_embeds.to(device, dtype=dtype)
    if negative_pooled_prompt_embeds is not None:
        negative_pooled_prompt_embeds = negative_pooled_prompt_embeds.to(device, dtype=dtype)

    pipe = StableDiffusion3Pipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        text_encoder=None,
        text_encoder_2=None,
        text_encoder_3=None,
        tokenizer=None,
        tokenizer_2=None,
        tokenizer_3=None,
    ).to(device)

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(dynamic_ncols=True)

    image = pipe(
        prompt_embeds=prompt_embeds,
        negative_prompt_embeds=negative_prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
    ).images[0]
    image.save(output_image)
    print(f"Saved image to: {output_image}")


def main():
    parser = argparse.ArgumentParser(description="SD3.5M prompt pre-encode demo")
    parser.add_argument("--model_path", required=True, help="SD3.5M model path")
    parser.add_argument("--prompt", default="A capybara holding a sign that reads Hello World")
    parser.add_argument("--embeds_path", default="sd3_prompt_embeds.pt")
    parser.add_argument("--output_image", default="sd3_preencoded.png")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--num_steps", type=int, default=40)
    parser.add_argument("--guidance_scale", type=float, default=4.5)
    args = parser.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16 if args.dtype == "fp16" else torch.float32

    save_prompt_embeds(args.model_path, args.prompt, args.embeds_path, device=args.device, dtype=dtype)
    generate_with_preencoded(
        args.model_path,
        args.embeds_path,
        args.output_image,
        device=args.device,
        dtype=dtype,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
    )


if __name__ == "__main__":
    main()
