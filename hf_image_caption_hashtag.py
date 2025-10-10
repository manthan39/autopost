import os
import openai
import json
import time

# ✅ Make sure your OpenAI API key is set as an environment variable
# export OPENAI_API_KEY="your-key-here"
openai.api_key = os.getenv("OPENAI_API_KEY")

if not openai.api_key:
    raise RuntimeError("Please set OPENAI_API_KEY as an environment variable.")

# ============ Step 1: Generate prompt variations using ChatGPT ============

def generate_prompt_variations(reference_prompt, n=3):
    system_msg = {
        "role": "system",
        "content": "You create short, creative variations of prompts for image generation. "
                   "Each variation must be 6-20 words. Provide them as separate lines."
    }
    user_msg = {
        "role": "user",
        "content": f"Reference prompt:\n\"{reference_prompt}\"\n\nCreate {n} unique variations."
    }

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[system_msg, user_msg],
        temperature=0.9
    )

    text = response.choices[0].message.content
    variations = [line.strip() for line in text.splitlines() if line.strip()]
    return variations[:n]


# ============ Step 2: Generate images with DALL·E ============

def generate_image(prompt, index):
    response = openai.Image.create(
        prompt=prompt,
        n=1,
        size="1024x1024"  # or 512x512, 1024x1024
    )
    image_url = response["data"][0]["url"]
    return image_url


# ============ Step 3: Create caption + hashtags ============

def generate_caption_and_hashtags(prompt):
    system_msg = {
        "role": "system",
        "content": (
            "You write short social media captions and hashtags. "
            "Return valid JSON with keys: caption, hashtags. "
            "Caption <= 140 characters. Hashtags = 5 to 10 items, each with #."
        )
    }
    user_msg = {
        "role": "user",
        "content": f"Create caption and hashtags for this prompt:\n\"{prompt}\""
    }

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[system_msg, user_msg],
        temperature=0.8
    )

    raw = response.choices[0].message.content.strip()
    # Try to parse JSON
    try:
        data = json.loads(raw)
        # Normalize hashtags
        data["hashtags"] = [
            h if h.startswith("#") else "#" + h.replace(" ", "")
            for h in data.get("hashtags", [])
        ]
        return data
    except:
        # fallback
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

    print("Reference Prompt:")
    print(reference_prompt)
    print()

    print(f"Generating {num_variations} prompt variations...")
    variations = generate_prompt_variations(reference_prompt, num_variations)

    results = []
    for i, variation in enumerate(variations, start=1):
        print(f"\nVariation {i}: {variation}")

        # Generate Image
        try:
            image_url = generate_image(variation, i)
            print(f"Image URL: {image_url}")
        except Exception as e:
            print(f"Error generating image: {e}")
            image_url = None

        # Generate Caption + Hashtags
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

        time.sleep(1)  # small delay to avoid rate limits

    # Save to a JSON file
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n✅ Done! Results saved to results.json")


if __name__ == "__main__":
    main()
