"""Telegram bot (aiogram 3, MIT): /status shows the current table statuses.

Only chats listed in ``bot.allowed_chat_ids`` get an answer: the bot runs on the
restaurant's network and must not leak data to whoever finds it.
TODO: push notifications from alerts (subscribe to EventBus "alert" events),
per-chat camera filters.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from aiogram import Bot, Dispatcher
from aiogram.filters import Command
from aiogram.types import Message

from app.config import BotSettings

log = logging.getLogger(__name__)

STATUS_ICONS = {
    "free": "🟢",
    "checking": "🟡",
    "occupied": "🔴",
    "needs_cleaning": "🟠",
    "away": "🔵",
    "unknown": "⚪",
}


def format_status(tables: list[dict]) -> str:
    if not tables:
        return "No tables are being monitored."
    lines = []
    for t in sorted(tables, key=lambda t: (t["camera_id"], t["table_id"])):
        icon = STATUS_ICONS.get(t["status"], "?")
        people = f" ({t['people']})" if t.get("people") else ""
        lines.append(f"{icon} {t['name'] or t['table_id']}: {t['status']}{people}")
    free = sum(t["status"] == "free" for t in tables)
    return f"Free: {free}/{len(tables)}\n" + "\n".join(lines)


def build_dispatcher(cfg: BotSettings, get_tables: Callable[[], list[dict]]) -> Dispatcher:
    dp = Dispatcher()

    @dp.message(Command("status"))
    async def status(message: Message) -> None:
        if message.chat.id not in cfg.allowed_chat_ids:
            log.warning("Ignored /status from chat %s (not in allowed_chat_ids)", message.chat.id)
            return
        await message.answer(format_status(get_tables()))

    return dp


async def run_bot(cfg: BotSettings, get_tables: Callable[[], list[dict]]) -> None:
    if not cfg.enabled or cfg.token is None:
        log.info("Telegram bot disabled")
        return
    bot = Bot(cfg.token.get_secret_value())
    log.info("Telegram bot started")
    await build_dispatcher(cfg, get_tables).start_polling(bot, handle_signals=False)
