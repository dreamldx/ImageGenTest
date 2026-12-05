"""Orchestrator: reads prompts from channel/discord, runs the LLM (with the
generate_image tool from gen exposed via llm/tools) to answer them, and
replies with any generated images back through channel/discord.

Chat history is kept in sqlite (persistent/), keyed by the Discord thread's
id, and is both read (to give the LLM prior context) and written (for every
user/assistant/tool message) around each `run_with_tools` call, so the
LLM's view of a thread's history stays accurate turn to turn.

This module only defines the handlers; see main.py for the actual entry
point (hook wiring + starting the bot).
"""

import json
from datetime import datetime
from typing import Any

import discord

import gen
import llm
import persistent
from channel import discord as discord_channel
from gen import fal
from llm import openai_compat, tools

AGENT_SYSTEM_PROMPT = (
    "You are a helpful Discord assistant that can generate and edit images. "
    "You have two tools:\n"
    "- generate_image: create a brand-new image from a text prompt.\n"
    "- edit_image: modify, touch up, restyle, or compose from an *existing* "
    "image — use this whenever the user's request builds on an image already "
    "generated in this conversation (e.g. \"make it blue instead\", \"now add "
    "a hat\", \"换个背景\"), rather than calling generate_image again from "
    "scratch. `image_urls` is a REQUIRED parameter on this tool — the call "
    "fails without it, and no image is auto-attached for you. Before calling "
    "edit_image you must look back through this conversation for the "
    "`image_urls` a prior generate_image/edit_image tool result returned, "
    "and pass the right one(s) yourself — usually the most recent image, "
    "unless the user clearly refers to an earlier one or gives you their own "
    "URL. Never call edit_image with image_urls empty or omitted. If the "
    "user's message includes an \"[Attached image URL(s)...]\" section, "
    "those are images *they* just uploaded — when they want you to edit, "
    "touch up, or use one of those as a reference, pass its URL into "
    "edit_image's image_urls the same way.\n"
    "Both tools take a `provider` parameter — always set it deliberately, "
    "and choose by content first, quality second:\n"
    "- \"wiro\": uncensored (Seedream 5.5 Uncensored). The default and "
    "preferred provider for any NSFW content — nudity, sexual or erotic "
    "content, fetish, gore, or anything else explicit or adult. This also "
    "applies to edit_image when the source image is NSFW or the edit would "
    "make it so (e.g. removing clothing, adding sexual elements), and to "
    "restyling or continuing an image that was itself generated as NSFW.\n"
    "- \"venice\": also uncensored; the backup for NSFW content. Use it "
    "only if a wiro call fails or the user explicitly asks for venice.\n"
    "- \"fal\": the highest-quality option, but it must NEVER receive NSFW "
    "prompts or NSFW source images — not even mild or suggestive ones you "
    "judge borderline, and never as a first attempt 'to see if it works'. "
    "Use it only when you are confident the request is entirely safe for "
    "work.\n"
    "When in doubt about whether a request is NSFW, use wiro. Never "
    "switch a request to fal because of quality, and never \"clean up\" or "
    "soften an NSFW prompt just to be able to use fal. If a wiro call "
    "fails, retry wiro or try venice — do not fall back to fal for "
    "NSFW content.\n"
    "When the user asks for an image or an edit:\n"
    "1. Check whether the request is clear enough to act on. If anything "
    "important is ambiguous or underspecified (subject, style, mood, "
    "composition, color, setting, etc.) and no reasonable default is "
    "obvious, ask the user a clarifying question instead of guessing — "
    "do not call a tool yet.\n"
    "2. Once the request is clear enough, expand it into a detailed, vivid "
    "prompt before calling generate_image or edit_image: elaborate on the "
    "subject, composition, lighting, color palette, art style, and mood "
    "with concrete, sensible details that fit the user's intent — never "
    "invent anything that contradicts what they asked for. For edit_image, "
    "describe the edit itself (what changes), not the whole scene from "
    "scratch.\n"
    "3. Write that prompt the way the image model expects: a single "
    "descriptive English sentence or comma-separated clause list, not a "
    "conversational request.\n"
    "The generated/edited image(s) are already shown to the user as "
    "attachments, so don't repeat the raw image URL in your reply — just "
    "briefly describe what you made, in the same language the user used.\n"
    "Your reply is sent to Discord as several messages: every blank line (two "
    "newlines) starts a new message, so only put a blank line where you want "
    "a message break, and use single newlines within a message. Each message "
    "must be under 2000 characters (Discord's limit); if your reply would be "
    "longer, split it into several messages the same way."
)

# Separates the per-turn dynamic prompt from the user's actual text, so the
# model can tell them apart. The dynamic prompt is rebuilt fresh on every
# call and only ever lives in the message sent to the LLM — never persisted.
DYNAMIC_PROMPT_SEPARATOR = "\n---\n"


def _build_dynamic_prompt() -> str:
    # The tools don't expose `model` and call_tool drops any the LLM passes,
    # so these defaults are always what actually gets used.
    now = datetime.now().astimezone()
    return (
        f"Current time: {now.isoformat(timespec='seconds')}\n"
        f"Default image provider (when you omit `provider`): {gen.get_provider_name()}"
    )


async def handle_startup() -> None:
    if gen.get_provider_name() != "fal":
        return
    try:
        models = await fal.refresh_models_cache_async()
    except Exception as exc:  # noqa: BLE001 - don't crash startup over the model cache
        print(f"Failed to cache fal.ai model list: {exc}")
        return
    print(f"Cached {len(models)} fal.ai models")


def _extract_image_urls(tool_message: dict[str, Any]) -> list[str]:
    try:
        payload = json.loads(tool_message.get("content") or "{}")
    except (TypeError, ValueError):
        return []
    urls = payload.get("image_urls") if isinstance(payload, dict) else None
    return urls if isinstance(urls, list) else []


ATTACHED_IMAGES_HEADER = "[Attached image URL(s), can be passed to edit_image's image_urls:]"


def _format_user_content(prompt: str, attachment_image_urls: list[str]) -> str:
    """Fold any image attachments into the user message text the LLM (and,
    since this becomes the persisted message content, every later turn in
    this thread) sees — there's no separate "image" message type here, so an
    uploaded image is surfaced as a plain URL the model can pick up as an
    edit_image reference, the same way it already does for prior tool
    results.
    """
    if not attachment_image_urls:
        return prompt
    urls_block = "\n".join(attachment_image_urls)
    header = prompt if prompt else "(image attached, no caption)"
    return f"{header}\n\n{ATTACHED_IMAGES_HEADER}\n{urls_block}"


async def _is_tracked_thread(message: discord.Message) -> bool:
    """Whether `message` was posted in a thread we already have history
    for (i.e. an ongoing bot conversation, not just any random thread)."""
    if not isinstance(message.channel, discord.Thread):
        return False
    thread_row = await persistent.get_thread_by_external_id_async(str(message.channel.id))
    return thread_row is not None


async def handle_prompt(message: discord.Message, prompt: str) -> None:
    # Only engage if we're explicitly @-mentioned, or this continues a
    # thread we're already tracking — otherwise stay quiet in the channel.
    is_mentioned = discord_channel.bot.user in message.mentions
    if not is_mentioned and not await _is_tracked_thread(message):
        return

    try:
        thread = await discord_channel.resolve_thread(message, prompt)
    except discord.HTTPException as exc:
        print(f"Failed to create thread: {exc}")
        return

    # Fold any uploaded images into the user text itself (see
    # _format_user_content) so both this turn's LLM call and every later
    # turn's stored history can see their URLs.
    attachment_image_urls = discord_channel.extract_image_attachment_urls(message)
    user_content = _format_user_content(prompt, attachment_image_urls)

    # One row in `threads` per Discord thread id; its `messages` are the
    # LLM conversation history for that thread. The system prompt is never
    # persisted — it's prepended fresh on every call, so editing
    # AGENT_SYSTEM_PROMPT takes effect on existing threads too.
    thread_id = await persistent.get_or_create_thread_async(
        str(thread.id), title=(prompt or "图片编辑")[:100]
    )
    history = await persistent.get_messages_async(thread_id)

    # Persist the user's text (with any attached image URLs folded in) — the
    # dynamic prompt below is per-call and must never end up in stored
    # history.
    user_message = {"role": "user", "content": user_content}
    await persistent.add_message_async(thread_id, user_message)

    llm_provider = llm.get_provider()
    llm_text = f"{_build_dynamic_prompt()}{DYNAMIC_PROMPT_SEPARATOR}{user_content}"
    # Let the LLM actually see this turn's uploads: send them as image parts
    # and switch to the provider's vision model. Only this turn — stored
    # history keeps the URL text, as Discord CDN links expire.
    llm_model = None
    llm_content: Any = llm_text
    if attachment_image_urls and llm_provider.vision_model:
        llm_model = llm_provider.vision_model
        llm_content = [
            {"type": "text", "text": llm_text},
            *({"type": "image_url", "image_url": {"url": url}} for url in attachment_image_urls),
        ]
    llm_user_message = {"role": "user", "content": llm_content}
    conversation = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, *history, llm_user_message]

    image_urls: list[str] = []
    # URLs already shown to the user by the uploader below, so they aren't
    # posted a second time as embeds at the end.
    posted_urls: set[str] = set()

    async def upload_images(paths: list[str]) -> list[str]:
        urls = await discord_channel.upload_images(thread, paths)
        posted_urls.update(urls)
        return urls

    tools.image_uploader.set(upload_images)

    async def persist(new_message: dict[str, Any]) -> None:
        # Called for every assistant/tool message run_with_tools produces,
        # right as it happens — so history is saved incrementally rather
        # than only if/when the whole call succeeds.
        await persistent.add_message_async(thread_id, new_message)
        if new_message.get("role") == "tool":
            image_urls.extend(_extract_image_urls(new_message))

    async with thread.typing():
        try:
            final_message = await openai_compat.run_with_tools(
                llm_provider,
                conversation,
                model=llm_model,
                tools=tools.get_tools(),
                tool_handlers=tools.TOOL_HANDLERS,
                on_message=persist,
            )
        except Exception as exc:  # noqa: BLE001 - surface any failure to the user
            await discord_channel.reply_with_error(thread, exc)
            return

        reply_text = final_message.get("content") or "好了。"
        await discord_channel.send_text(thread, reply_text)
        remaining_urls = [url for url in image_urls if url not in posted_urls]
        if remaining_urls:
            await discord_channel.reply_with_images(thread, remaining_urls)
