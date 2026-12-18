
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("BREVO_API_KEY")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")

# Enter your own VIT email address here
RECEIVER_EMAIL = "samyak.12612057@vit.edu"

url = "https://api.brevo.com/v3/smtp/email"

headers = {
    "accept": "application/json",
    "api-key": API_KEY,
    "content-type": "application/json"
}

data = {
    "sender": {
        "name": "VIT Student Registration",
        "email": SENDER_EMAIL
    },
    "to": [
        {
            "email": RECEIVER_EMAIL
        }
    ],
    "subject": "VIT Registration - Test Email",
    "textContent": "Congratulations! Your Brevo email integration is working."
}

if not API_KEY or not SENDER_EMAIL:
    print("ERROR: Check your .env file.")
else:
    response = requests.post(
        url,
        headers=headers,
        json=data,
        timeout=20
    )

    print("Status code:", response.status_code)
    print("Response:", response.text)
