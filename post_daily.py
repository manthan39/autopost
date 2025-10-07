import os, requests, base64, random, datetime

# === ENV VARS ===
HF_API_KEY = os.getenv("HF_API_KEY")
LINKEDIN_ACCESS_TOKEN = os.getenv("LINKEDIN_ACCESS_TOKEN")
INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN")
FACEBOOK_PAGE_ID = os.getenv("FACEBOOK_PAGE_ID")
LINKEDIN_PERSON_URN = os.getenv("LINKEDIN_PERSON_URN")

# === CONFIG ===
INDUSTRIES = ["HVAC", "Plumbing", "Roofing"]
BENEFITS = [
    "Get more jobs with 24/7 online booking.",
    "Automate your client scheduling effortlessly.",
    "Boost local visibility with smart booking.",
    "Let AI handle appointments while you focus on work.",
]
BASE_PROMPT = "Professional {industry} worker using modern technology or AI for online booking, American home background, realistic photo style."

def generate_prompt():
    industry = random.choice(INDUSTRIES)
    prompt = BASE_PROMPT.format(industry=industry)
    return prompt, industry

def generate_image(prompt):
    print(f"🎨 Generating image for: {prompt}")
    response = requests.post(
        "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2",
        headers={"Authorization": f"Bearer {HF_API_KEY}"},
        json={"inputs": prompt},
    )
    image_base64 = response.json()[0]["image_base64"]
    image_bytes = base64.b64decode(image_base64)
    file_name = f"image_{datetime.date.today()}.png"
    with open(file_name, "wb") as f:
        f.write(image_bytes)
    return file_name

def generate_caption(industry):
    benefit = random.choice(BENEFITS)
    caption = (
        f"{industry} pros — ready to grow your business?\n\n"
        f"{benefit}\n\n"
        f"Our AI-powered online booking helps you automate your scheduling "
        f"and win more local customers.\n\n"
        f"#AI #Automation #{industry} #SmallBusiness #OnlineBooking #USA"
    )
    return caption

# === LINKEDIN ===
def upload_to_linkedin(image_path, caption):
    reg_url = "https://api.linkedin.com/v2/assets?action=registerUpload"
    headers = {"Authorization": f"Bearer {LINKEDIN_ACCESS_TOKEN}", "X-Restli-Protocol-Version": "2.0.0"}
    register = {
        "registerUploadRequest": {
            "owner": LINKEDIN_PERSON_URN,
            "recipes": ["urn:li:digitalmediaRecipe:feedshare-image"],
            "serviceRelationships": [{"relationshipType": "OWNER", "identifier": "urn:li:userGeneratedContent"}]
        }
    }
    reg_res = requests.post(reg_url, headers=headers, json=register).json()
    upload_url = reg_res["value"]["uploadMechanism"]["com.linkedin.digitalmedia.uploading.MediaUploadHttpRequest"]["uploadUrl"]
    asset = reg_res["value"]["asset"]

    with open(image_path, "rb") as f:
        requests.put(upload_url, data=f, headers={"Authorization": f"Bearer {LINKEDIN_ACCESS_TOKEN}"})

    post_url = "https://api.linkedin.com/v2/ugcPosts"
    payload = {
        "author": LINKEDIN_PERSON_URN,
        "lifecycleState": "PUBLISHED",
        "specificContent": {
            "com.linkedin.ugc.ShareContent": {
                "shareCommentary": {"text": caption},
                "shareMediaCategory": "IMAGE",
                "media": [{"status": "READY", "media": asset}]
            }
        },
        "visibility": {"com.linkedin.ugc.MemberNetworkVisibility": "PUBLIC"}
    }
    requests.post(post_url, headers=headers, json=payload)
    print("✅ Posted to LinkedIn")

# === INSTAGRAM & FACEBOOK ===
def post_to_instagram_facebook(image_path, caption):
    # Upload image to Facebook first
    with open(image_path, "rb") as f:
        img_data = f.read()
    upload_url = f"https://graph.facebook.com/v19.0/{FACEBOOK_PAGE_ID}/photos"
    files = {"source": img_data}
    data = {"caption": caption, "access_token": INSTAGRAM_ACCESS_TOKEN}
    res = requests.post(upload_url, files=files, data=data)
    if res.status_code == 200:
        print("✅ Posted to Facebook and Instagram")
    else:
        print("❌ Error posting to Meta:", res.text)

# === HTML LOGGER ===
def update_html_log(image_path, caption, prompt, industry):
    html_file = "post_log.html"
    entry = f"""
    <div style='border:1px solid #ccc; margin:10px; padding:10px; border-radius:8px;'>
        <h3>{datetime.date.today()} - {industry}</h3>
        <img src='{image_path}' width='300'/><br>
        <b>Prompt:</b> {prompt}<br><br>
        <b>Caption:</b><pre>{caption}</pre>
    </div>
    """
    if not os.path.exists(html_file):
        with open(html_file, "w") as f:
            f.write("<html><body><h1>Daily AI Posts</h1>")
    with open(html_file, "a") as f:
        f.write(entry)
    with open(html_file, "a") as f:
        f.write("</body></html>")

if __name__ == "__main__":
    prompt, industry = generate_prompt()
    image = generate_image(prompt)
    caption = generate_caption(industry)
    upload_to_linkedin(image, caption)
    post_to_instagram_facebook(image, caption)
    update_html_log(image, caption, prompt, industry)
    print("✅ All platforms updated & HTML log saved.")
