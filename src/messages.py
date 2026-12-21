"""Write a campaign message from the engine's decision.

The language model only writes text. The engine has already made the decision.
Without an API key, a fixed template is used, so the app always works.

Settings (environment variables): LLM_API_KEY, LLM_MODEL and LLM_BASE_URL.
Any service with an OpenAI-compatible /chat/completions endpoint can be used.
"""
import json
import os
import urllib.request

from src.data import CONTROL

PRODUCTS = {"Mens E-Mail": "men's collection", "Womens E-Mail": "women's collection"}


def template_message(campaign, segment):
    if campaign == CONTROL:
        return "No message: the expected return does not cover the campaign cost."
    opening = "We have missed you!" if segment.startswith("Lapsed") else "Thanks for shopping with us."
    return f"Subject: New in our {PRODUCTS[campaign]}\n\n{opening} Take a look at the latest arrivals in our {PRODUCTS[campaign]}."


def build_prompt(campaign, segment):
    return (
        f"Write a short, friendly marketing e-mail for our {PRODUCTS[campaign]}. "
        f"The customer group is: {segment}. Give a subject line and at most 50 words. "
        "Do not invent discounts, prices, deadlines or product names, "
        "and do not mention customer data or scoring."
    )


def write_message(campaign, segment, timeout=20):
    """Return (message, source), where source is 'template' or the model's name."""
    key, model = os.getenv("LLM_API_KEY"), os.getenv("LLM_MODEL")
    base = os.getenv("LLM_BASE_URL", "").rstrip("/")
    fallback = template_message(campaign, segment)
    if campaign == CONTROL or not (key and model and base.startswith("https://")):
        return fallback, "template"
    body = {"model": model, "messages": [{"role": "user", "content": build_prompt(campaign, segment)}]}
    request = urllib.request.Request(
        f"{base}/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = json.load(response)["choices"][0]["message"]["content"].strip()
        return (text, model) if text else (fallback, "template")
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return fallback, "template"
