import os
import json
import time
import requests
import google.generativeai as generativeai

# ================== Configure API Key ==================
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("Please set GOOGLE_API_KEY as an environment variable.")

generativeai.configure(api_key=API_KEY)

# ================== Step 1: Generate single prompt variation ==================
def generate_prompt_variation(reference_prompt):
    response = generativeai.chat(
        model="models/text-bison-001",
        messages=[
            {"author": "system", "content": "Create a single short, creative variation of a prompt for image generation (6-20 words)."},
            {"author": "user", "content": f"Reference prompt:\n\"{reference_prompt}\"\nCreate 1 unique variation."}
        ],
        temperature=0.9
    )
    return response.last.strip()

# ================== Step 2: Generate image and wait ==================
def generate_image(prompt):
    print("Generating image...")
    response = generativeai.generate_image(
        model="models/images-bison-001",
        prompt=prompt
    )
    # Wait until image is generated
    image_url = response[0].uri
    while True:
        resp = requests.head(image_url)
        if resp.status_code == 200:
            break
        print("Waiting for image generation...")
        time.sleep(2)
    return image_url

# ================== Step 3: Download image ==================
def save_image(url, filename="latest_image.png"):
    resp = requests.get(url)
    if resp.status_code == 200:
        with open(filename, "wb") as f:
            f.write(resp.content)
        print(f"Saved image as {filename}")
    else:
        raise RuntimeError(f"Failed to download image: {url}")

# ================== Step 4: Generate caption + hashtags ==================
def generate_caption_and_hashtags(prompt):
    response = generativeai.chat(
        model="models/text-bison-001",
        messages=[
            {"author": "system",
             "content": "Write a short social media caption (<=140 chars) and 5-10 hashtags starting with #. Return valid JSON: {'caption':..., 'hashtags':[...]}."},
            {"author": "user", "content": f"Create caption and hashtags for this prompt:\n\"{prompt}\""}
        ],
        temperature=0.8
    )
    text = response.last
    try:
        parsed = json.loads(text)
        parsed["hashtags"] = [h if h.startswith("#") else "#" + h.replace(" ", "") for h in parsed.get("hashtags", [])]
        return parsed
    except Exception:
        return {"caption": text.strip(), "hashtags": ["#image", "#art"]}

# ================== MAIN ==================
def main():
    reference_prompt = (
        "A cozy coffee shop interior at golden hour, plants on windowsill, "
        "vintage posters on the walls, warm film-like lighting"
    )
    print("Reference Prompt:\n", reference_prompt)

    variation = generate_prompt_variation(reference_prompt)
    print("\nPrompt Variation:\n", variation)

    image_url = generate_image(variation)
    print("Image URL:", image_url)
    save_image(image_url, "latest_image.png")

    ch = generate_caption_and_hashtags(variation)
    print("Caption:", ch["caption"])
    print("Hashtags:", ", ".join(ch["hashtags"]))

    results = {
        "variation_prompt": variation,
        "image_url": image_url,
        "caption": ch["caption"],
        "hashtags": ch["hashtags"]
    }

    with open("results_gemini.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n✅ Done! Image saved and results written.")

if __name__ == "__main__":
    main()
