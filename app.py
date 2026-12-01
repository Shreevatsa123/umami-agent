"""Gradio chat page for Umami.ai. Render starts it with `python app.py`."""

import asyncio
import os
import re
import traceback

import gradio as gr

from umami_core import ask_umami, create_umami

umami_app = None
startup_lock = asyncio.Lock()


async def get_umami():
    """Build the system on the first message, so the page itself loads right away."""
    global umami_app
    async with startup_lock:
        if umami_app is None:
            umami_app = await create_umami()
    return umami_app


def user_id_from_name(name: str) -> str:
    """Turn the name a user types into a memory id, e.g. 'Sam Lee' -> 'sam_lee'."""
    return re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_") or "guest"


def file_path(f):
    """Gradio versions pass uploaded files as a path, a dict, or an object with .path."""
    if isinstance(f, str):
        return f
    if isinstance(f, dict):
        return f.get("path")
    return getattr(f, "path", None)


def last_exchange(history) -> tuple[str | None, str | None]:
    """Return the last user message and Umami reply, for both Gradio history formats."""
    if not history:
        return None, None
    if isinstance(history[-1], dict):
        texts = [(m.get("role"), m.get("content")) for m in history if isinstance(m.get("content"), str)]
        user = next((c for r, c in reversed(texts) if r == "user"), None)
        bot = next((c for r, c in reversed(texts) if r == "assistant"), None)
        return user, bot
    user, bot = history[-1][0], history[-1][1]
    return (user if isinstance(user, str) else None), (bot if isinstance(bot, str) else None)


def add_context(text: str, history) -> str:
    """If Umami just asked a question, include it so the user's answer makes sense on its own."""
    user, bot = last_exchange(history)
    if bot and "?" in bot:
        return f'(Earlier in this chat I said: "{(user or "")[:300]}" and you asked: "{bot[:500]}")\n\n{text}'
    return text


async def respond(message, history, name, request: gr.Request):
    if isinstance(message, dict):
        text = (message.get("text") or "").strip()
        files = message.get("files") or []
    else:
        text, files = str(message or "").strip(), []
    image_path = file_path(files[-1]) if files else None

    if not text and not image_path:
        return "Tell me what you have and what you'd like to cook, or attach a fridge photo or receipt."

    user_id = user_id_from_name(name)
    session = getattr(request, "session_hash", None) or "web"
    goal = add_context(text, history) if text else "Help me plan a meal using what is in this photo."

    try:
        app = await get_umami()
        return await ask_umami(app, goal, user_id, f"{user_id}-{session}", image_path)
    except Exception as e:
        traceback.print_exc()
        if any(word in str(e).lower() for word in ("rate", "quota", "429", "resource_exhausted")):
            return "I've hit my free API limit for the moment. Please try again in a minute."
        return "Sorry, something went wrong on my side. Please try again in a minute."


demo = gr.ChatInterface(
    fn=respond,
    multimodal=True,
    textbox=gr.MultimodalTextbox(
        file_types=["image"],
        placeholder="What do you have, and what do you feel like cooking? You can attach a fridge photo or receipt.",
    ),
    additional_inputs=[
        gr.Textbox(value="guest", label="Your name",
                   info="Umami remembers your allergies, diets and dislikes under this name."),
    ],
    additional_inputs_accordion=gr.Accordion("Your name", open=True),
    title="Umami.ai",
    description=(
        "Find the flavor that fits your lifestyle. Tell me what's in your fridge, how much time "
        "and money you have, and any allergies. The first message after the app wakes up can take "
        "a minute or two."
    ),
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
