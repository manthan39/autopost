import os
import json
import requests
import time

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Please set GOOGLE_API_KEY as an environment variable.")

HEADERS = {
    "Authorization": f"Bearer {GOOGLE_API_KEY}",
    "Content-Type": "application/json"
}

# ================== Step 1: Generate prompt variation ==================
def generate_prompt_variation(reference_prompt):
    url = "https://gemini.googleapis.com/v1beta/models/gemini-1.5-chat:generateMessage"

    payload = {
        "prompt": [
            {
                "role": "system",
                "content": "Create a single short, creative variation of a prompt for image generation (6-20 words)."
            },
            {
                "role": "user",
                "content": f"Reference prompt:\n\"{reference_prompt}\"\nCreate 1 unique variation."
            }
        ],
        "temperature": 0.9,
        "maxOutputTokens": 200
    }

    resp = requests.post(url, headers=HEADERS, json=payload)
    resp.raise_for_status()
    data = resp.json()

    # Extract text output (depends on Gemini response format)
    try:
        text = data["candidates"][0]["content"][0]["text"]
        return text.strip()
    except Exception:
        raise RuntimeError("Failed to extract prompt variation from Gemini response.")

# ================== Step 2: Generate image ==================
def generate_image(prompt):
    url = "https://gemini.googleapis.com/v1beta/models/gemini-2.5-flash-image:generateMessage"

    payload = {
        "prompt": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.9,
        "maxOutputTokens": 1024
    }

    resp = requests.post(url, headers=HEADERS, json=payload)
    resp.raise_for_status()
    data = resp.json()

    # Extract first image URL
    try:
        image_url = data["candidates"][0]["content"][0]["image_url"]["url"]
        return image_url
    except Exception:
        raise RuntimeError("Failed to extract image URL from Gemini response.")

# ================== Step 3: Download/replace latest image ==================
def save_latest_image(url, filename="latest_image.png"):
    resp = requests.get(url)
    if resp.status_code == 200:
        with open(filename, "wb") as f:
            f.write(resp.content)
        print(f"Saved/updated image: {filename}")
    else:
        raise RuntimeError(f"Failed to download image: {url}")

# ================== Step 4: Generate caption + hashtags ==================
def generate_caption_and_hashtags(prompt):
    url = "https://gemini.googleapis.com/v1beta/models/gemini-1.5-chat:generateMessage"

    payload = {
        "prompt": [
            {"role": "system",
             "content": "Write a short social media caption (<=140 chars) and 5-10 hashtags starting with #. "
                        "Return valid JSON: {'caption':..., 'hashtags':[...]}."},
            {"role": "user",
             "content": f"Create caption and hashtags for this prompt:\n\"{prompt}\""}
        ],
        "temperature": 0.8,
        "maxOutputTokens": 200
    }

    resp = requests.post(url, headers=HEADERS, json=payload)
    resp.raise_for_status()
    data = resp.json()

    try:
        text = data["candidates"][0]["content"][0]["text"]
        parsed = json.loads(text)
        parsed["hashtags"] = [h if h.startswith("#") else "#" + h.replace(" ", "") for h in parsed.get("hashtags", [])]
        return parsed
    except Exception:
        return {"caption": text.strip(), "hashtags": ["#image", "#art"]}

# ================== MAIN EXECUTION ==================
def main():
    reference_prompt = (
        "A cozy coffee shop interior at golden hour, plants on windowsill, "
        "vintage posters on the walls, warm film-like lighting"
    )

    print("Reference Prompt:\n", reference_prompt)

    # 1 prompt variation
    variation = generate_prompt_variation(reference_prompt)
    print("\nPrompt Variation:\n", variation)

    # Generate image
    image_url = generate_image(variation)
    print("Image URL:", image_url)
    save_latest_image(image_url, "latest_image.png")

    # Generate caption + hashtags
    ch = generate_caption_and_hashtags(variation)
    print("Caption:", ch["caption"])
    print("Hashtags:", ", ".join(ch["hashtags"]))

    # Save results
    results = {
        "variation_prompt": variation,
        "image_url": image_url,
        "caption": ch["caption"],
        "hashtags": ch["hashtags"]
    }

    with open("results_gemini.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n✅ Done! Latest image saved as 'latest_image.png'.")
    print("Results saved in 'results_gemini.json'.")

if __name__ == "__main__":
    main()
