import asyncio
import threading
import time
from typing import Dict, Any, Optional
from collections import deque

from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import (
    Application, ApplicationBuilder, CommandHandler, MessageHandler,
    ConversationHandler, ContextTypes, filters
)

# Map user_id to table_number (replace with your own IDs/tables)
USER_TABLES = {
    1374333108: 1,
    1222634802: 2,
    975050887: 3,
}

MEALS = ["?? Meal1", "?? Meal2", "?? Meal3"]
SELECT_MEAL = 1

# A single lock to protect shared state across threads (bot thread <-> main BT thread)
_state_lock = threading.Lock()

def _make_app(token: str, robot_state: Dict[str, Any]) -> Application:
    app = ApplicationBuilder().token(token).build()

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_id = update.effective_user.id
        table_number = USER_TABLES.get(user_id)
        if table_number is None:
            await update.message.reply_text(
                "Sorry, you don't have a registered table. Please contact the admin."
            )
            return ConversationHandler.END

        context.user_data["table_number"] = table_number
        kb = ReplyKeyboardMarkup([[m] for m in MEALS], one_time_keyboard=True, resize_keyboard=True)
        await update.message.reply_text(
            f"Welcome! Your table number is {table_number}\nPlease choose your meal:",
            reply_markup=kb
        )
        return SELECT_MEAL

    async def select_meal(update: Update, context: ContextTypes.DEFAULT_TYPE):
        meal = (update.message.text or "").strip()
        if meal not in MEALS:
            kb = ReplyKeyboardMarkup([[m] for m in MEALS], one_time_keyboard=True, resize_keyboard=True)
            await update.message.reply_text("Invalid choice. Please select a valid meal:", reply_markup=kb)
            return SELECT_MEAL

        table_number = context.user_data.get("table_number")
        if table_number is None:
            await update.message.reply_text("No table linked to you. Please send /start again.")
            return ConversationHandler.END

        # Append order to FIFO queue (thread-safe)
        with _state_lock:
            if "orders" not in robot_state or robot_state["orders"] is None:
                robot_state["orders"] = deque()
            order = {
                "table_number": int(table_number),
                "meal": meal,
                "ts": time.time(),  # enqueue timestamp (optional)
            }
            robot_state["orders"].append(order)
            queue_pos = len(robot_state["orders"])  # position after appending

        await update.message.reply_text(
            f"? Your order has been registered: {meal} for table {table_number}.\n"
            f"Queue position: {queue_pos}\n"
            f"show the robot your ok after taking your order",
            reply_markup=ReplyKeyboardRemove()
        )
        await update.message.reply_text("You can place another order later using /start.")
        return ConversationHandler.END

    async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("Conversation cancelled.", reply_markup=ReplyKeyboardRemove())
        return ConversationHandler.END

    conv = ConversationHandler(
        entry_points=[CommandHandler("start", start)],
        states={SELECT_MEAL: [MessageHandler(filters.TEXT & ~filters.COMMAND, select_meal)]},
        fallbacks=[CommandHandler("cancel", cancel)],
        conversation_timeout=180,
    )
    app.add_handler(conv)
    return app
_thread: Optional[threading.Thread] = None

def start_bot_in_background(robot_state: Dict[str, Any], token: str):
    """
    Start Telegram bot in a background thread (non-blocking).
    Ensures a FIFO deque exists in robot_state["orders"].
    """
    global _thread
    if _thread and _thread.is_alive():
        return

    with _state_lock:
        if "orders" not in robot_state or robot_state["orders"] is None:
            from collections import deque
            robot_state["orders"] = deque()

    def _runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        app = _make_app(token, robot_state)
        # Run without signal handlers since we're in a thread
        loop.run_until_complete(app.run_polling(stop_signals=None))

    _thread = threading.Thread(target=_runner, name="telegram-bot-thread", daemon=True)
    _thread.start()

def stop_bot():
    """Simple placeholder; actual stop happens on process exit."""
    pass