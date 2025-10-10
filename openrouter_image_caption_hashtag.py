import os
import json
import requests
from openai import OpenAI

# Initialize Google Gemini client
client = OpenAI(
    base_url="https://gemini.googleapis.com/v1",  # replace with actual Gemini endpoint if needed
    api_key=os.getenv("GOOGLE_API_KEY")
)

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("Please set GOOGLE_API_KEY as an environment variable.")

# ============ Step 1: Generate single prompt variation ============
def generate_prompt_variation(reference_prompt):
    system_msg = {
        "role": "system",
        "content": "You create a single short, creative variation of a prompt for image generation (6-20 words)."
    }
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Reference prompt:\n\"{reference_prompt}\"\nCreate 1 unique variation."}
        ]
    }

    response = client.chat.completions.create(
        model="gemini-1.5-chat",  # text generation
        messages=[system_msg, user_msg],
        temperature=0.9
    )

    text = response.choices[0].message.content.strip()
    return text

# ============ Step 2: Generate image ============
def generate_image(prompt):
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": prompt}
        ]
    }

    response = client.chat.completions.create(
        model="gemini-2.5-flash-image",  # image generation
        messages=[user_msg],
        temperature=0.9
    )

    try:
        image_url = response.choices[0].message.content[0]['image_url']['url']
        return image_url
    except Exception:
        return None

# ============ Step 3: Save/replace the image ============
def save_latest_image(url, filename="latest_image.png"):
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
            "Write a short social media caption (<=140 chars) and 5-10 hashtags starting with #. "
            "Return valid JSON: {'caption':..., 'hashtags':[...]}."
        )
    }
    user_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"Create caption and hashtags for this prompt:\n\"{prompt}\""}
        ]
    }

    response = client.chat.completions.create(
        model="gemini-1.5-chat",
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
        return {"caption": raw, "hashtags": ["#image", "#art"]}

# ============ MAIN EXECUTION ============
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
