import os
import json
import time
import requests
from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()  # optional, loads .env for HF_API_KEY

HF_API_KEY = os.getenv("HF_API_KEY")
if not HF_API_KEY:
    raise RuntimeError("Set HF_API_KEY environment variable (Hugging Face API key).")

HEADERS = {"Authorization": f"Bearer {HF_API_KEY}"}

# Default models (you can replace these)
TEXT_GEN_MODEL = "google/flan-t5-large"       # strong instruction-following model
IMAGE_MODEL = "stabilityai/stable-diffusion-2" # text->image model (via HF Inference)

# ----- Helpers for calling Hugging Face Inference API -----

def hf_text_generation(model: str, prompt: str, max_new_tokens: int = 128) -> str:
    """
    Call HF text generation model and return the generated text.
    """
    url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.8,
            "do_sample": True,
            "top_k": 50
        }
    }
    resp = requests.post(url, headers=HEADERS, json=payload, timeout=120)
    resp.raise_for_status()
    # The HF inference API returns either a list of dicts or a string depending on model.
    data = resp.json()
    # Many instruction models return [{"generated_text":"..."}]
    if isinstance(data, list) and "generated_text" in data[0]:
        return data[0]["generated_text"]
    # Sometimes it's simple string
    if isinstance(data, str):
        return data
    # Fallback: try to extract plausible text
    try:
        return json.dumps(data)
    except Exception:
        return str(data)


def hf_image_generation(model: str, prompt: str, out_path: str) -> None:
    """
    Call HF text->image inference and save the returned image binary to out_path.
    The Inference API for image models returns image bytes (image/png) when Accept header not set to JSON.
    """
    url = f"https://api-inference.huggingface.co/models/{model}"
    payload = {"inputs": prompt}
    # request binary response
    headers = HEADERS.copy()
    # Tell the API to return an image PNG
    headers["Accept"] = "image/png"
    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(resp.content)


# ----- Domain-specific prompt engineering -----

VARIATION_INSTRUCTION = (
    "You are an assistant that, given an example image prompt, creates short, "
    "creative variations suitable as prompts for text-to-image generation. "
    "Return exactly N variations, separated by newline, each on its own line, "
    "each variation around 6-20 words, avoid long sentences. "
    "Don't number them. Use vivid sensory language."
)

CAPTION_HASHTAGS_INSTRUCTION = (
    "You are an assistant that, given an image-generation prompt, writes a compact JSON object with two keys:\n"
    "  - caption: a single-sentence social-media style caption (<= 140 characters).\n"
    "  - hashtags: a JSON array of 5-10 hashtags (each starting with #), no spaces inside tags.\n"
    "Return ONLY a valid JSON object.\n"
    "Example output:\n"
    '{"caption": "A golden retriever chasing autumn leaves in a city park.", "hashtags": ["#dog", "#autumn", "#citypark", "#petphotography", "#goldenretriever"]}\n\n'
)


def make_variation_prompt(sample_prompt: str, n: int) -> str:
    return (
        f"{VARIATION_INSTRUCTION}\n\n"
        f"Example prompt (reference):\n\"{sample_prompt}\"\n\n"
        f"Return {n} variations now:"
    )


def make_caption_hashtag_prompt(variation_prompt: str) -> str:
    return (
        f"{CAPTION_HASHTAGS_INSTRUCTION}\n\n"
        f"Image generation prompt:\n\"{variation_prompt}\"\n\n"
        "Now produce the JSON object."
    )


# ----- High-level workflow functions -----

def generate_variations(sample_prompt: str, n: int = 3) -> List[str]:
    prompt = make_variation_prompt(sample_prompt, n)
    raw = hf_text_generation(TEXT_GEN_MODEL, prompt, max_new_tokens=200)
    # split by lines and filter blank lines
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    # If model returned a JSON or long text, try to extract last n short lines
    variations = []
    for line in lines:
        # discard lines that look like commentary or JSON
        if len(variations) < n:
            # remove leading numeric prefixes (1., -)
            cleaned = line
            if cleaned.split(" ", 1)[0].rstrip(".").isdigit():
                cleaned = " ".join(cleaned.split(" ")[1:])
            variations.append(cleaned.strip().strip('"'))
    # if not enough, just use sample prompt + small tweaks
    if len(variations) < n:
        variations += [f"{sample_prompt} (variant {i+1})" for i in range(n - len(variations))]
    return variations[:n]


def generate_caption_and_hashtags(variation: str) -> Dict:
    prompt = make_caption_hashtag_prompt(variation)
    raw = hf_text_generation(TEXT_GEN_MODEL, prompt, max_new_tokens=150)
    # The model was instructed to return JSON only. Try to parse it.
    # If it returns extra text, find the first '{' and last '}'.
    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        json_text = raw[start:end]
        parsed = json.loads(json_text)
        # Normalize hashtags: ensure they start with #
        parsed["hashtags"] = [h if h.startswith("#") else f"#{h.lstrip()}".replace(" ", "") for h in parsed.get("hashtags", [])]
        return parsed
    except Exception:
        # fallback: attempt naive parsing
        lines = raw.splitlines()
        caption = lines[0].strip() if lines else ""
        hashtags = []
        for line in lines:
            if "#" in line:
                hashtags.extend([part.strip() for part in line.split() if part.startswith("#")])
        if not hashtags:
            hashtags = ["#photo"]
        return {"caption": caption, "hashtags": hashtags}


# ----- Example run / CLI -----

def main():
    # Example sample prompt (user will supply their own normally)
    sample_prompt = (
        "A cozy coffee shop interior at golden hour, plants on windowsill, "
        "vintage posters on the walls, warm film-like lighting"
    )

    # You could get these from CLI or input() in real usage:
    NUM_VARIANTS = 4
    GENERATE_IMAGES = True   # set False to skip actual image generation

    print("Sample prompt (reference):")
    print(sample_prompt)
    print()

    print(f"Generating {NUM_VARIANTS} prompt variations...")
    variations = generate_variations(sample_prompt, NUM_VARIANTS)
    for i, v in enumerate(variations, 1):
        print(f"{i}. {v}")
    print()

    results = []
    for i, variant in enumerate(variations, 1):
        print(f"-> Generating caption & hashtags for variant {i}...")
        ch = generate_caption_and_hashtags(variant)
        record = {
            "variant_index": i,
            "variant_prompt": variant,
            "caption": ch.get("caption"),
            "hashtags": ch.get("hashtags")
        }

        # Generate image and save
        if GENERATE_IMAGES:
            filename = f"generated_image_variant_{i}.png"
            try:
                print(f"   Generating image for variant {i} (this may take a while)...")
                hf_image_generation(IMAGE_MODEL, variant, filename)
                print(f"   Saved image to {filename}")
                record["image_path"] = filename
            except Exception as e:
                print(f"   Image generation failed: {e}")
                record["image_path"] = None

        results.append(record)
        # polite small delay to avoid rate issues
        time.sleep(1)

    # Print summary
    print("\n=== Summary ===")
    for r in results:
        print(f"Variant {r['variant_index']}:")
        print(" Prompt:", r["variant_prompt"])
        print(" Caption:", r["caption"])
        print(" Hashtags:", ", ".join(r["hashtags"]) if r["hashtags"] else "[]")
        print(" Image:", r.get("image_path"))
        print("--------")

    # Save results to JSON
    out_json = "captions_hashtags_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results written to {out_json}")


if __name__ == "__main__":
    main()
