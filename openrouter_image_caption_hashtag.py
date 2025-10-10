"""
openrouter_image_caption_hashtag_latest.py

Requirements:
    pip install openai requests

Usage:
    export OPENROUTER_API_KEY="your_openrouter_api_key"
    python openrouter_image_caption_hashtag_latest.py
"""

import os
import json
import time
import requests
from openai import OpenAI

# Initialize OpenRouter client
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

if not os.getenv("OPENROUTER_API_KEY"):
    raise RuntimeError("Please set OPENROUTER_API_KEY as an environment variable.")

# Optional headers for site ranking
EXTRA_HEADERS = {
    "HTTP-Referer": "https://your-site.com",
    "X-Title": "My Image Generation App"
}

# ============ Step 1: Generate prompt variations ============

def generate_prompt_variations(reference_prompt, n=3):
    system_msg = {
        "role": "system",
        "content": "You create short, creative variations of prompts for image generation. Each variation must be 6-20 words."
    }
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Reference prompt:\n\"{reference_prompt}\"\nCreate {n} unique variations."}
        ]
    }

    response = client.chat.completions.create(
        extra_headers=EXTRA_HEADERS,
        model="gpt-4o-mini",  # ✅ Valid OpenRouter text model
        messages=[system_msg, user_msg],
        temperature=0.9
    )

    text = response.choices[0].message.content
    variations = [line.strip() for line in text.splitlines() if line.strip()]
    return variations[:n]

# ============ Step 2: Generate images ============

def generate_image(prompt):
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt}
        ]
    }

    response = client.chat.completions.create(
        extra_headers=EXTRA_HEADERS,
        model="google/gemini-2.5-flash-image",  # ✅ Valid image model
        messages=[user_msg],
        temperature=0.9
    )

    # Extract first generated image URL
    try:
        image_url = response.choices[0].message.content[0]['image_url']['url']
        return image_url
    except Exception:
        return None

# ============ Step 3: Save/replace the image ============

def save_latest_image(url, filename="latest_image.png"):
    """
    Downloads the image from URL and replaces the previous one.
    """
    if url:
        resp = requests.get(url)
        if resp.status_code == 200:
            with open(filename, "wb") as f:
                f.write(resp.content)
            print(f"Saved/updated image: {filename}")
        else:
            print(f"Failed to download image: {url}")

# ============ Step 4: Generate caption + hashtags ============

def generate_caption_and_hashtags(prompt):
    system_msg = {
        "role": "system",
        "content": (
            "You write short social media captions and hashtags. "
            "Return valid JSON with keys: caption, hashtags. "
            "Caption <= 140 characters. Hashtags = 5 to 10 items, each starting with #."
        )
    }
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Create caption and hashtags for this prompt:\n\"{prompt}\""}
        ]
    }

    response = client.chat.completions.create(
        extra_headers=EXTRA_HEADERS,
        model="gpt-4o-mini",  # ✅ Text model
        messages=[system_msg, user_msg],
        temperature=0.8
    )

    raw = response.choices[0].message.content.strip()
    try:
        data = json.loads(raw)
        data["hashtags"] = [
            h if h.startswith("#") else "#" + h.replace(" ", "")
            for h in data.get("hashtags", [])
        ]
        return data
    except:
        return {
            "caption": raw,
            "hashtags": ["#image", "#art"]
        }

# ============ MAIN EXECUTION ============

def main():
    reference_prompt = (
        "A cozy coffee shop interior at golden hour, plants on windowsill, "
        "vintage posters on the walls, warm film-like lighting"
    )
    num_variations = 3

    print("Reference Prompt:\n", reference_prompt)
    print("\nGenerating prompt variations...")
    variations = generate_prompt_variations(reference_prompt, num_variations)
    results = []

    for i, variation in enumerate(variations, start=1):
        print(f"\nVariation {i}: {variation}")

        # Generate image
        try:
            image_url = generate_image(variation)
            print(f"Image URL: {image_url}")

            # Save/replace the latest image
            save_latest_image(image_url, "latest_image.png")

        except Exception as e:
            print(f"Error generating image: {e}")
            image_url = None

        # Generate caption + hashtags
        ch = generate_caption_and_hashtags(variation)
        print("Caption:", ch["caption"])
        print("Hashtags:", ", ".join(ch["hashtags"]))

        results.append({
            "variation_index": i,
            "variation_prompt": variation,
            "image_url": image_url,
            "caption": ch["caption"],
            "hashtags": ch["hashtags"]
        })

        time.sleep(1)

    # Save results
    with open("results_openrouter.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n✅ Done! Latest image saved as 'latest_image.png'.")
    print("Results with captions & hashtags saved in 'results_openrouter.json'")

if __name__ == "__main__":
    main()
