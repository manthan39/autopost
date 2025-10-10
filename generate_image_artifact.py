import os
import time
import json
import base64
import requests
from google import genai
from google.genai import types

# ================== Configure API Key ==================
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise RuntimeError("Please set GEMINI_API_KEY in environment variables.")

# ================== Helpers ==================
def convert_image_to_base64(image_bytes):
    return base64.b64encode(image_bytes).decode("utf-8")

def convert_base64_to_bytes(data):
    return base64.b64decode(data)

# ================== Generate Content ==================
def generate_content(prompt_text, image_bytes=None, mime_type=None):
    client = genai.Client(api_key=API_KEY)
    parts = [types.Part(text=prompt_text)]
    if image_bytes:
        parts.append(types.Part(inline_data=types.Blob(
            mime_type=mime_type or "image/png",
            data=image_bytes
        )))

    contents = [types.Content(parts=parts)]
    config = types.GenerateContentConfig(response_modalities=["IMAGE", "TEXT"])

    images = []
    collected_text = []

    for chunk in client.models.generate_content_stream(model="gemini-2.0-flash-exp", contents=contents, config=config):
        if not chunk.candidates:
            continue
        candidate = chunk.candidates[0]
        content = candidate.content
        if not content or not content.parts:
            continue
        part = content.parts[0]

        if hasattr(part, "inline_data") and part.inline_data and part.inline_data.data:
            images.append(convert_image_to_base64(part.inline_data.data))
        elif hasattr(part, "text") and part.text:
            collected_text.append(part.text)

    return collected_text, images

# ================== MAIN ==================
def main():
    reference_prompt = (
        "A cozy coffee shop interior at golden hour, plants on windowsill, "
        "vintage posters on the walls, warm film-like lighting"
    )

    # Step 1: Create a single variation prompt
    variation_instruction = f"Create a single short, creative variation of this prompt (6-20 words):\n\"{reference_prompt}\""
    collected_text, _ = generate_content(variation_instruction)
    if collected_text:
        variation_prompt = collected_text[0]
    else:
        variation_prompt = reference_prompt  # fallback
    print("Prompt Variation:\n", variation_prompt)

    # Step 2: Generate single image from variation prompt
    images = []
    retries = 3
    for _ in range(retries):
        _, images = generate_content(variation_prompt)
        if images:
            break
        time.sleep(2)

    if not images:
        raise RuntimeError("Failed to generate image after multiple attempts.")

    image_data = images[0]
    with open("latest_image.png", "wb") as f:
        f.write(convert_base64_to_bytes(image_data))
    print("Saved image as latest_image.png")

    # Step 3: Save results JSON
    results = {
        "reference_prompt": reference_prompt,
        "variation_prompt": variation_prompt,
        "image_file": "latest_image.png"
    }
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("Saved results.json")

if __name__ == "__main__":
    main()
