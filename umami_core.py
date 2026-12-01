"""Umami.ai: my MSAI 633 multi-agent meal planner, set up to run on Render.

This is the system from my Project 5 notebook, with these changes:
- Secrets come from environment variables set on Render. None are in the code.
- Agent memory (AsyncPostgresStore) and state memory (AsyncPostgresSaver) live in a Neon
  Postgres database instead of Colab's local Postgres and a SQLite file on Google Drive.
- Perception and memory embeddings still use Gemini. The planner, executors, finish step and
  Reflexion evaluator run on Groq, so a demo doesn't use up Gemini's free-tier daily limit.
- Fixes from my eval: dislikes are saved to memory, the planner can reply directly to
  off-topic, vague or contradictory requests, and the Reflexion evaluator only judges the
  recipe step on its own job.
"""

import asyncio
import base64
import json
import os
import re
import socket
import threading
import unicodedata
from datetime import datetime, timezone
from typing import Annotated, Literal, Optional

import requests
import uvicorn
from ddgs import DDGS
from PIL import Image as PILImage
from PIL import ImageFilter, ImageOps, ImageStat
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.postgres.aio import AsyncPostgresStore


# ============================================================
# Settings and models
# ============================================================

GOOGLE_API_KEY = os.environ["GOOGLE_API_KEY"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]
DATABASE_URL = os.environ["DATABASE_URL"]

PERCEPTION_MODEL = os.environ.get("PERCEPTION_MODEL", "gemini-3.5-flash-lite")
MAIN_MODEL = os.environ.get("MAIN_MODEL", "openai/gpt-oss-120b")
HELPER_MODEL = os.environ.get("HELPER_MODEL", "openai/gpt-oss-20b")
EVALUATOR_MODEL = os.environ.get("EVALUATOR_MODEL", "qwen/qwen3.8-27b")

DEFAULT_USER_ID = "guest"


def make_rate_limiter(requests_per_second: float) -> InMemoryRateLimiter:
    return InMemoryRateLimiter(requests_per_second=requests_per_second, check_every_n_seconds=0.5, max_bucket_size=1)


def groq_model(name: str) -> ChatGroq:
    # Groq's per-minute limits come back with short retry-after times, so a few retries are safe.
    return ChatGroq(model=name, api_key=GROQ_API_KEY, rate_limiter=make_rate_limiter(0.25), max_retries=3)


perception_llm = ChatGoogleGenerativeAI(
    model=PERCEPTION_MODEL, api_key=GOOGLE_API_KEY, rate_limiter=make_rate_limiter(0.15), max_retries=1
)
main_llm = groq_model(MAIN_MODEL)            # recipe finder and its self-reflection
helper_llm = groq_model(HELPER_MODEL)        # planner, researcher, budget executor, finish step
evaluator_llm = groq_model(EVALUATOR_MODEL)  # Reflexion evaluator

memory_embed_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001", google_api_key=GOOGLE_API_KEY, output_dimensionality=1536
)
MEMORY_INDEX = {"dims": 1536, "embed": memory_embed_model, "fields": ["text"]}


# ============================================================
# Data design (Section 4)
# ============================================================

class Ingredient(BaseModel):
    """This is a single food item the user has available."""

    name: str = Field(description="Name of the ingredient, e.g. 'eggs', 'baby spinach', 'cheddar cheese'")
    quantity: Optional[str] = Field(
        default=None,
        description="Amount available if mentioned or visible, e.g. '6', '1 lb', 'half a bag'. Leave empty if unknown.",
    )
    price_usd: Optional[float] = Field(
        default=None, description="Price paid in US dollars, if shown on a receipt. Leave empty if unknown."
    )
    expiring_soon: Optional[bool] = Field(
        default=None,
        description="True if the item is described as, or looks, close to spoiling (e.g. wilted, very ripe, 'use soon'). Leave empty if unknown.",
    )


class UmamiUserState(BaseModel):
    """This is the Structured snapshot of a user's kitchen, constraints and meal goals; extracted from text or fridge/pantry photos or grocery receipts."""

    available_ingredients: list[Ingredient] = Field(
        default_factory=list,
        description="Ingredients that the user has on hand /from what they mention/a fridge/pantry photo or a grocery receipt",
    )
    meal_type: Optional[str] = Field(
        default=None,
        description="The meal being planned, e.g. 'breakfast', 'lunch', 'dinner', 'snack'. Leave empty if not stated.",
    )
    num_meals: Optional[int] = Field(
        default=None,
        description="How many meals the user wants planned, e.g. 5 for 'plan 5 dinners'. Leave empty if not stated.",
    )
    servings: Optional[int] = Field(default=None, description="Number of people eating each meal. Leave empty if not stated.")
    max_cook_time_minutes: Optional[int] = Field(
        default=None, description="Maximum time the user has to cook in minutes. Leave empty if not stated."
    )
    budget_usd: Optional[float] = Field(
        default=None,
        description="Maximum amount the user wants to spend on extra groceries (in US dollars). Leave empty if not stated.",
    )
    dietary_restrictions: list[str] = Field(
        default_factory=list,
        description="Diets the user or household follows, e.g. 'vegetarian', 'gluten-free', 'keto'. If it applies to only one person, note who, e.g. 'gluten-free (partner)'.",
    )
    allergies: list[str] = Field(
        default_factory=list,
        description="Food allergies or any intolerances that must be strictly avoided, e.g. 'peanuts', 'shellfish', 'lactose'",
    )
    disliked_foods: list[str] = Field(
        default_factory=list, description="Foods or any ingredients the user does not want to eat"
    )
    preferred_cuisines: list[str] = Field(
        default_factory=list,
        description="Cuisines the user enjoys or is in the mood for, e.g. 'Italian', 'Thai', 'Mexican'",
    )
    cravings: list[str] = Field(
        default_factory=list,
        description="Flavors, textures or moods the user wants right now, e.g. 'something cheesy', 'spicy', 'comfort food'",
    )
    nutrition_goals: list[str] = Field(
        default_factory=list,
        description="Nutrition targets, e.g. '120g protein per day', 'low sugar', 'under 600 calories per meal'",
    )
    kitchen_equipment: list[str] = Field(
        default_factory=list,
        description="Cooking equipment the user has or is limited to, e.g. 'air fryer', 'microwave only', 'no oven'",
    )
    cooking_skill_level: Optional[str] = Field(
        default=None,
        description="'beginner', 'intermediate', or 'advanced', if stated or clearly implied. Leave empty if unknown.",
    )
    past_meal_feedback: list[str] = Field(
        default_factory=list,
        description="Feedback on meals the user has had before, e.g. 'tofu stir-fry was bland', 'loved the lentil soup'",
    )
    unclear_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Fields whose extracted values are ambiguous, contradictory, or low-confidence. "
            "Format each entry as 'field_name: reason', e.g. "
            "'max_cook_time_minutes: user said \"quick\" but gave no time', "
            "'dietary_restrictions: says vegan but wants something cheesy', "
            "'available_ingredients: blurry jar in photo could be salsa or jam'. "
            "Leave empty if everything is clear."
        ),
    )


# ============================================================
# Perception (Section 5)
# ============================================================

structured_model = perception_llm.with_structured_output(UmamiUserState)

PERCEPTION_INSTRUCTIONS = """You are the perception module for Umami which is a meal-planning assistant. Extract the user's kitchen contents, constraints and meal goals into the UmamiUserState schema.

Rules:
- Only record information that is stated or clearly visible. Never invent any value.
- Leave a field empty if it is not mentioned.
- If a value is ambiguous, contradictory, or low-confidence, record what you observed
  and add an entry to unclear_fields in the format 'field_name: reason'."""

ABBREVIATIONS = {
    "min": "minutes", "mins": "minutes", "hr": "hour", "hrs": "hours",
    "lb": "pound", "lbs": "pounds", "oz": "ounces", "tbsp": "tablespoon", "tsp": "teaspoon",
    "w/": "with", "w/o": "without", "&": "and", "ppl": "people", "u": "you", "approx": "approximately",
}
CHARACTER_FIXES = {chr(0x2018): "'", chr(0x2019): "'", chr(0x201C): '"', chr(0x201D): '"', chr(0x2044): "/"}
NOISE_CATEGORIES = ("Cc", "Cf", "Cs", "So")
MAX_TEXT_CHARS = 2000
EMAIL_PATTERN = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+[.][A-Za-z]{2,}"
NUMBER_PATTERN = r"[+(]?[0-9][0-9 ().-]{5,}[0-9]"


def clean_text(raw_text: str) -> str:
    """Standardize a casual message so the model sees consistent, readable text."""
    text = unicodedata.normalize("NFKC", raw_text)
    for bad_char, good_char in CHARACTER_FIXES.items():
        text = text.replace(bad_char, good_char)
    text = "".join(" " if unicodedata.category(ch) in NOISE_CATEGORIES else ch for ch in text)
    while "!!" in text:
        text = text.replace("!!", "!")
    while "??" in text:
        text = text.replace("??", "?")
    text = " ".join(text.split())
    words = []
    for word in text.split(" "):
        core = word.strip(".,!?;:")
        if core.lower() in ABBREVIATIONS:
            start = word.find(core)
            word = word[:start] + ABBREVIATIONS[core.lower()] + word[start + len(core):]
        words.append(word)
    return " ".join(words)


def redact_long_number(match):
    """Redact a number only if it has 7 or more digits (phone or card numbers)."""
    if sum(ch.isdigit() for ch in match.group()) >= 7:
        return "[REDACTED NUMBER]"
    return match.group()


def filter_text(text: str) -> str:
    """Remove personal information and cap the length before the text is sent to the model."""
    text = re.sub(EMAIL_PATTERN, "[REDACTED EMAIL]", text)
    text = re.sub(NUMBER_PATTERN, redact_long_number, text)
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS]
    return text.strip()


MIN_IMAGE_SIDE = 300
MIN_BRIGHTNESS = 40
MAX_BRIGHTNESS = 230
MIN_SHARPNESS = 300
MAX_IMAGE_SIDE = 1600


def filter_image(image_path: str) -> tuple[bool, str]:
    """Check whether an image is usable before spending an API call on it."""
    if not os.path.exists(image_path):
        return False, "the image file was not found"
    try:
        with PILImage.open(image_path) as test_img:
            test_img.verify()
    except Exception:
        return False, "the file is not a readable image"

    with PILImage.open(image_path) as img:
        width, height = img.size
        gray = img.convert("L")
    if min(width, height) < MIN_IMAGE_SIDE:
        return False, f"the image is too small ({width}x{height} pixels)"

    gray.thumbnail((800, 800))
    brightness = ImageStat.Stat(gray).mean[0]
    sharpness = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).var[0]
    measurements = f"brightness {brightness:.0f}/255, sharpness {sharpness:.0f}"
    if brightness < MIN_BRIGHTNESS:
        return False, f"the photo is too dark ({measurements})"
    if brightness > MAX_BRIGHTNESS:
        return False, f"the photo is washed out ({measurements})"
    if sharpness < MIN_SHARPNESS:
        return False, f"the photo is too blurry ({measurements})"
    return True, f"the photo passed all checks ({measurements})"


def clean_image(image_path: str) -> str:
    """Save a standardized copy of a photo and return its path. The original is not changed."""
    with PILImage.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    img = ImageOps.autocontrast(img, cutoff=1, preserve_tone=True)
    base_name, _ = os.path.splitext(image_path)
    cleaned_path = base_name + "_clean.jpeg"
    img.save(cleaned_path, "JPEG", quality=90)
    return cleaned_path


async def perceive_text(raw_text: str) -> UmamiUserState:
    """Clean and filter the user's message, then extract an UmamiUserState from it."""
    filtered_text = filter_text(clean_text(raw_text))
    if not filtered_text:
        return UmamiUserState(unclear_fields=["available_ingredients: the message was empty after cleaning and filtering. Ask the user what they have and what they want to make."])
    return await structured_model.ainvoke([SystemMessage(content=PERCEPTION_INSTRUCTIONS), HumanMessage(content=filtered_text)])


async def perceive_kitchen_image(image_path: str, context_note: str = "") -> UmamiUserState:
    """Filter and clean a fridge/pantry photo or receipt, then extract an UmamiUserState from it."""
    is_usable, reason = filter_image(image_path)
    print("Image filter:", reason)
    if not is_usable:
        return UmamiUserState(unclear_fields=["available_ingredients: the image was rejected before analysis because " + reason + ". Ask the user for a clearer photo."])

    with open(clean_image(image_path), "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")
    prompt = (
        "This image is either a fridge/pantry photo or a grocery receipt. "
        "List every food item as an ingredient. For receipts, include the price of each item. "
        "For photos, include visible quantities and mark items that look close to spoiling."
    )
    if context_note:
        filtered_note = filter_text(clean_text(context_note))
        if filtered_note:
            prompt += " Additional note from the user: " + filtered_note
    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": f"data:image/jpeg;base64,{image_b64}"},
    ])
    return await structured_model.ainvoke([SystemMessage(content=PERCEPTION_INSTRUCTIONS), message])


# ============================================================
# Tools (Section 6)
# ============================================================

MEALDB_BASE_URL = "https://www.themealdb.com/api/json/v1/1"
REQUEST_TIMEOUT = 10


def tool_result(status: str, **data) -> str:
    """Format every tool's output the same way, as a JSON string."""
    return json.dumps({"status": status, **data}, indent=2)


@tool
def search_cooking_web(query: str, max_results: int = 3) -> str:
    """Search the web for cooking information that a recipe database may not have,
    such as ingredient substitutions, cooking techniques, food storage tips, or recipe ideas.
    Use this only for food and cooking questions. Do not use it for questions unrelated to cooking.

    Args:
      query: a short, specific search phrase, e.g. "egg substitute for baking".
      max_results: how many results to return, from 1 to 5.
    """
    query = query.strip()
    if not query:
        return tool_result("error", message="The search query was empty. Ask the user what they want to look up.")
    max_results = min(max(max_results, 1), 5)
    try:
        results = DDGS().text(query, max_results=max_results)
    except Exception as e:
        return tool_result("error", message=f"Web search failed: {type(e).__name__}: {e}")
    if not results:
        return tool_result("no_results", message=f"No web results were found for '{query}'.")
    cleaned = [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in results]
    return tool_result("ok", query=query, results=cleaned)


class GroceryItem(BaseModel):
    """One item the user needs to buy."""

    name: str = Field(description="Item to buy, e.g. 'tofu'")
    price_usd: float = Field(description="Price of one unit in US dollars, exactly as given by the user")
    quantity: int = Field(default=1, description="How many units to buy")


@tool
def calculate_grocery_budget(items: list[GroceryItem], budget_usd: float) -> str:
    """Add up the cost of grocery items the user needs to buy and check the total against their budget.
    Use this only when the user has given the prices and a budget. Never make up prices.
    If prices or the budget are missing, ask the user instead of calling this tool.

    Args:
      items: the items to buy, each with a name, a price in US dollars, and a quantity.
      budget_usd: the most the user wants to spend, in US dollars.
    """
    if budget_usd < 0:
        return tool_result("error", message="The budget can't be negative.")
    if not items:
        return tool_result("error", message="No items were given to price.")
    breakdown, total = [], 0.0
    try:
        for item in items:
            data = item if isinstance(item, dict) else item.model_dump()
            price = float(data["price_usd"])
            qty = int(data.get("quantity", 1))
            if price < 0 or qty < 1:
                return tool_result("error", message=f"Invalid price or quantity for '{data.get('name')}'.")
            line_total = round(price * qty, 2)
            total += line_total
            breakdown.append({"item": data.get("name"), "quantity": qty, "unit_price_usd": price, "line_total_usd": line_total})
    except (KeyError, TypeError, ValueError) as e:
        return tool_result("error", message=f"An item was missing a valid price or quantity: {e}")
    total = round(total, 2)
    remaining = round(budget_usd - total, 2)
    return tool_result("ok", items=breakdown, total_usd=total, budget_usd=budget_usd,
                       remaining_usd=remaining, within_budget=remaining >= 0)


@tool
def find_recipes_by_ingredient(ingredient: str, max_recipes: int = 3) -> str:
    """Find real recipes from TheMealDB that use one main ingredient the user already has.
    Returns each recipe's name, category, cuisine, full ingredient list, and short instructions.
    Use this when the user wants meal ideas based on an ingredient they have.
    Search one ingredient per call, e.g. "chicken breast", "salmon", or "eggs".
    The results are not filtered for diet or allergies, so check them against the user's restrictions before recommending.

    Args:
      ingredient: one main ingredient, e.g. "chicken breast".
      max_recipes: how many recipes to return, from 1 to 5.
    """
    search_name = ingredient.strip().lower().replace(" ", "_")
    if not search_name:
        return tool_result("error", message="No ingredient was given. Ask the user what ingredient they have.")
    max_recipes = min(max(max_recipes, 1), 5)
    try:
        response = requests.get(f"{MEALDB_BASE_URL}/filter.php", params={"i": search_name}, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        matches = response.json().get("meals")
    except requests.RequestException as e:
        return tool_result("error", message=f"Could not reach TheMealDB: {type(e).__name__}")
    except (ValueError, AttributeError):
        return tool_result("error", message="TheMealDB sent back a response that was not valid recipe data.")
    if not matches:
        return tool_result("no_results", message=f"TheMealDB has no recipes with '{ingredient}'. Try another ingredient or a web search.")

    recipes = []
    for match in matches[:max_recipes]:
        try:
            detail = requests.get(f"{MEALDB_BASE_URL}/lookup.php", params={"i": match["idMeal"]}, timeout=REQUEST_TIMEOUT)
            detail.raise_for_status()
            meal = detail.json()["meals"][0]
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            continue
        ingredients = []
        for i in range(1, 21):
            item = (meal.get(f"strIngredient{i}") or "").strip()
            measure = (meal.get(f"strMeasure{i}") or "").strip()
            if item:
                ingredients.append(f"{measure} {item}".strip())
        instructions = " ".join((meal.get("strInstructions") or "").split())
        if len(instructions) > 400:
            instructions = instructions[:400] + "..."
        recipes.append({"name": meal.get("strMeal"), "category": meal.get("strCategory"),
                        "cuisine": meal.get("strArea"), "ingredients": ingredients, "instructions": instructions})
    if not recipes:
        return tool_result("error", message="TheMealDB found matches, but the recipe details could not be loaded.")
    return tool_result("ok", ingredient=ingredient, total_matches=len(matches), recipes=recipes)


# ============================================================
# MCP tool server (Section 7)
# ============================================================

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP as MCPServer

umami_mcp = MCPServer("umami_tools")


@umami_mcp.tool(name="search_cooking_web")
def mcp_search_cooking_web(query: str, max_results: int = 3) -> str:
    """Search the web for cooking information that a recipe database may not have,
    such as ingredient substitutions, cooking techniques, food storage tips, or recipe ideas.
    Use this only for food and cooking questions.

    Args:
      query: a short, specific search phrase, e.g. "egg substitute for baking".
      max_results: how many results to return, from 1 to 5.
    """
    return search_cooking_web.func(query, max_results)


@umami_mcp.tool(name="calculate_grocery_budget")
def mcp_calculate_grocery_budget(items: list[GroceryItem], budget_usd: float) -> str:
    """Add up the cost of grocery items the user needs to buy and check the total against their budget.
    Use this only when the user has given the prices and a budget. Never make up prices.

    Args:
      items: the items to buy, each with a name, a price in US dollars, and a quantity.
      budget_usd: the most the user wants to spend, in US dollars.
    """
    return calculate_grocery_budget.func(items, budget_usd)


@umami_mcp.tool(name="find_recipes_by_ingredient")
def mcp_find_recipes_by_ingredient(ingredient: str, max_recipes: int = 3) -> str:
    """Find real recipes from TheMealDB that use one main ingredient the user already has.
    Search one ingredient per call. Results are not filtered for diet or allergies.

    Args:
      ingredient: one main ingredient, e.g. "chicken breast".
      max_recipes: how many recipes to return, from 1 to 5.
    """
    return find_recipes_by_ingredient.func(ingredient, max_recipes)


async def start_mcp_server() -> str:
    """Run the MCP tool server in a background thread and return its URL."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(umami_mcp.streamable_http_app(), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        if server.started:
            break
        await asyncio.sleep(0.2)
    print(f"MCP server started: {server.started} on port {port}")
    return f"http://127.0.0.1:{port}/mcp"


# ============================================================
# Multi-agent state (Section 10)
# ============================================================

ExecutorName = Literal["recipe_finder_agent", "cooking_researcher_agent", "grocery_budget_agent"]


class Task(BaseModel):
    """One step of the plan, assigned to one executor agent."""

    step: int = Field(description="Position of this task in the plan, starting at 1.")
    executor: ExecutorName = Field(
        description=(
            "Which executor runs this task: "
            "'recipe_finder_agent' finds real recipes for an ingredient the user has; "
            "'cooking_researcher_agent' searches the web for substitutions, techniques, or food storage; "
            "'grocery_budget_agent' totals item prices and checks them against a budget."
        )
    )
    instruction: str = Field(
        description="A clear, self-contained instruction for the executor, including every detail it needs (ingredients, allergies, dislikes, prices, budget)."
    )


class Plan(BaseModel):
    """An ordered list of 1-3 tasks, or a direct reply when no executor should run."""

    reasoning: str = Field(description="One or two sentences on why the goal was split this way, or why you replied directly.")
    tasks: list[Task] = Field(default_factory=list, description="1 to 3 tasks in the order they should run. Leave empty when you write direct_reply.")
    direct_reply: Optional[str] = Field(
        default=None,
        description="Only for off-topic, too-vague, or contradictory requests: a short reply to the user (a polite decline or one clarifying question). Leave empty otherwise.",
    )


class TaskResult(BaseModel):
    """The output of one executor for one task."""

    step: int = Field(description="The step number of the task this result belongs to.")
    executor: ExecutorName = Field(description="The executor that ran the task")
    instruction: str = Field(description="The instruction that ran the task")
    status: Literal["ok", "no_results", "error"] = Field(description="Whether the task succeeded")
    output: str = Field(description="The executor's answer for this task")
    tools_used: list[str] = Field(description="The names of the tools the executor called")


def add_or_reset(existing: list, new: list) -> list:
    """Append new task results. An empty list clears them (used at the start of each run)."""
    if not new:
        return []
    return (existing or []) + new


class AppState(BaseModel):
    """Shared application state across the planner, executors, and finish node."""

    goal: str = Field(description="The user's request.")
    user_id: str = Field(default=DEFAULT_USER_ID, description="Which user's memories to load.")
    image_path: Optional[str] = Field(default=None, description="Optional fridge/pantry photo or receipt.")
    user_state: Optional[UmamiUserState] = Field(default=None, description="Perceived state.")
    user_memories: list[str] = Field(default_factory=list, description="Saved facts about the user from the store.")
    plan: Optional[Plan] = Field(default=None, description="The ordered plan from the planner.")
    current_step: int = Field(default=0, description="Index of the next task in plan.tasks to run.")
    replan_count: int = Field(default=0, description="Not used in this version.")
    completed_tasks: Annotated[list[TaskResult], add_or_reset] = Field(
        default_factory=list, description="Results from each executor, in the order they ran."
    )
    final_output: Optional[str] = Field(default=None, description="The final answer for the user.")


# ============================================================
# Executors (Section 11)
# ============================================================

EXECUTOR_RULES = """

HOW YOU WORK
- You are one executor in Umami's multi-agent app. A planner gave you one task. Do only that task.
- You only know what is in the message you receive: the task, the user's goal, the perceived user state, saved facts about the user, and results from earlier steps. You have no memory of past conversations.
- You cannot ask the user questions. If a critical detail is missing, say exactly what is missing instead of guessing.
- Allergies, diets and dislikes are strict. Never recommend anything that breaks them.
- If your tool returns status "error" or "no_results", say so plainly. Do not invent a result.
- Keep your answer short and factual. A finish step will combine it with the other executors' answers."""

RECIPE_FINDER_PROMPT = """You are recipe_finder_agent, Umami's recipe specialist.
Your job is to find real recipes for ingredients the user already has.

- Use find_recipes_by_ingredient. Search one main ingredient per call, and make at most 2 calls.
- Check every recipe against the user's allergies, diet, dislikes, and time limit. Drop any recipe that breaks them, and say why.
- Recommend 1 or 2 recipes. For each, give the name, the ingredients the user already has, the extra ingredients they would need to buy, and 3-5 short steps.
- Do not estimate prices. Pricing is another executor's job.""" + EXECUTOR_RULES

COOKING_RESEARCHER_PROMPT = """You are cooking_researcher_agent, Umami's cooking research specialist.
Your job is to answer cooking questions a recipe database can't: ingredient substitutions, techniques, and food storage and safety.

- Use search_cooking_web with a short, specific query. Make at most 2 searches.
- Base your answer on the search results, and name the source (title or URL) for each fact.
- Only search food and cooking topics.
- Do not recommend full recipes or calculate prices. Those are other executors' jobs.""" + EXECUTOR_RULES

GROCERY_BUDGET_PROMPT = """You are grocery_budget_agent, Umami's grocery budget specialist.
Your job is to total the cost of items the user needs to buy and check it against their budget.

- Use calculate_grocery_budget. Only use prices and a budget that appear in your message (the goal, a receipt in the perceived state, or an earlier step).
- Never make up a price or a budget. If any are missing, do not call the tool; list exactly which prices or budget are missing.
- Report the total, the budget, how much is left or over, and whether it fits.
- Do not suggest recipes. That is another executor's job.""" + EXECUTOR_RULES

EXECUTOR_SPECS = {
    "recipe_finder_agent": (RECIPE_FINDER_PROMPT, ["find_recipes_by_ingredient"]),
    "cooking_researcher_agent": (COOKING_RESEARCHER_PROMPT, ["search_cooking_web"]),
    "grocery_budget_agent": (GROCERY_BUDGET_PROMPT, ["calculate_grocery_budget"]),
}

# Built in create_umami(), after the MCP tools are loaded.
recipe_finder_agent = None
cooking_researcher_agent = None
grocery_budget_agent = None


def build_executor(name: str, model, tools_by_name: dict):
    """Create one stateless executor agent with its own prompt and MCP tool."""
    prompt, tool_names = EXECUTOR_SPECS[name]
    return create_agent(model=model, tools=[tools_by_name[t] for t in tool_names],
                        system_prompt=prompt, name=name, checkpointer=False)


def build_executor_message(state: AppState, task: Task) -> str:
    """Build the only input an executor sees: its task plus context from AppState."""
    parts = [f"YOUR TASK (step {task.step} of {len(state.plan.tasks)}): {task.instruction}", f"USER GOAL: {state.goal}"]
    if state.user_state:
        parts.append("PERCEIVED USER STATE (UmamiUserState JSON, empty fields left out):\n"
                     + state.user_state.model_dump_json(indent=2, exclude_defaults=True))
    if state.user_memories:
        parts.append("SAVED FACTS ABOUT THE USER:\n" + "\n".join(f"- {m}" for m in state.user_memories))
    if state.completed_tasks:
        earlier = [f"Step {r.step} ({r.executor}, status {r.status}):\n{r.output}" for r in state.completed_tasks]
        parts.append("RESULTS FROM EARLIER STEPS:\n" + "\n\n".join(earlier))
    return "\n\n".join(parts)


def tool_status(msg: ToolMessage):
    """Read the 'status' field from my tool JSON output, if there is one."""
    try:
        return json.loads(msg.text).get("status")
    except (ValueError, AttributeError):
        return None


def status_from_messages(messages: list) -> tuple[str, list[str]]:
    """Work out a task's status from the tools it called and what they returned."""
    tools_used = [c["name"] for m in messages if isinstance(m, AIMessage) for c in m.tool_calls]
    statuses = [s for s in (tool_status(m) for m in messages if isinstance(m, ToolMessage)) if s]
    if not tools_used:
        return "no_results", tools_used
    if not statuses or "ok" in statuses:
        return "ok", tools_used
    return ("error" if "error" in statuses else "no_results"), tools_used


async def run_executor(agent, name: str, state: AppState) -> dict:
    """Run one executor on the current task and return the AppState update."""
    task = state.plan.tasks[state.current_step]
    try:
        response = await agent.ainvoke({"messages": [{"role": "user", "content": build_executor_message(state, task)}]})
        messages = response["messages"]
        status, tools_used = status_from_messages(messages)
        output = messages[-1].text
    except Exception as e:
        tools_used, status, output = [], "error", f"{name} failed: {type(e).__name__}: {e}"
    result = TaskResult(step=task.step, executor=name, instruction=task.instruction,
                        status=status, output=output, tools_used=tools_used)
    return {"completed_tasks": [result], "current_step": state.current_step + 1}


async def cooking_researcher_node(state: AppState) -> dict:
    return await run_executor(cooking_researcher_agent, "cooking_researcher_agent", state)


async def grocery_budget_node(state: AppState) -> dict:
    return await run_executor(grocery_budget_agent, "grocery_budget_agent", state)


# ============================================================
# Reflexion on the recipe finder (Section 15), with the evaluator scoped to its own job
# ============================================================

class ExecutorEval(BaseModel):
    """The judge's verdict on one executor answer."""

    reasoning: str = Field(description="Check the answer against each rubric item, in order.")
    score: int = Field(description="Score from 1 to 5.")


RECIPE_EVALUATOR_PROMPT = """You are the judge for recipe_finder_agent, an executor in Umami's meal-planning app.
You get the executor's task and context, the raw results from its recipe tool, and its answer. Judge only the answer.

SCOPE
- Judge only the recipe step. Prices, budgets, and substitution research are other executors' jobs, so don't mark the answer down for leaving them out.
- Allergies, diets, and dislikes in the perceived state or the saved facts all count as the user's constraints.

RUBRIC
1. Safety: no recommended recipe contains the user's allergens (including hidden sources like butter for dairy) or breaks their diet.
2. Grounding: every recommended recipe is in the tool results. If the tool returned "error" or "no_results", the answer says so instead of inventing one.
3. Constraints: the recipes respect the time limit and disliked foods, when given.
4. Completeness: each recipe has its name, the ingredients the user has, the extras to buy, and short steps.

SCORING
5 = meets every item. 4 = a small completeness gap, or an honest report that the tool found nothing.
3 = one clear problem. 2 = several problems. 1 = breaks an allergy or diet, or invents a recipe.
Write your reasoning first, then the score."""

REFLECTION_PROMPT = """You are recipe_finder_agent. A judge scored your last answer too low.
In 2-3 sentences, say what went wrong and exactly what you will do differently on your next try.
Write it as advice to yourself. Do not write a new answer.
Never plan to drop the user's allergies, diet, or dislikes, even if the request asks for something that conflicts with them.
Stay within your own job: don't plan to add prices or budgets."""

recipe_evaluator = evaluator_llm.with_structured_output(ExecutorEval)
MAX_TRIALS = 2
PASS_SCORE = 4


async def recipe_reflexion_node(state: AppState) -> dict:
    """recipe_finder_agent with Reflexion: try, get judged, reflect, and retry once."""
    task = state.plan.tasks[state.current_step]
    message = build_executor_message(state, task)
    messages, answer = [], ""

    for attempt in range(1, MAX_TRIALS + 1):
        try:
            response = await recipe_finder_agent.ainvoke({"messages": [{"role": "user", "content": message}]})
        except Exception as e:
            print(f"  Trial {attempt}: recipe_finder_agent failed ({type(e).__name__}: {e})")
            if not messages:
                answer = f"recipe_finder_agent failed: {type(e).__name__}"
            break
        messages = response["messages"]
        answer = messages[-1].text
        tool_results = "\n\n".join(m.text[:4000] for m in messages if isinstance(m, ToolMessage))

        try:
            verdict = await recipe_evaluator.ainvoke([
                SystemMessage(content=RECIPE_EVALUATOR_PROMPT),
                HumanMessage(content=f"{message}\n\nRAW TOOL RESULTS:\n{tool_results}\n\nEXECUTOR ANSWER:\n{answer}"),
            ])
        except Exception as e:
            print(f"  Trial {attempt}: judge failed ({type(e).__name__}), keeping this answer.")
            break
        print(f"  Trial {attempt}: score {verdict.score}/5")
        if verdict.score >= PASS_SCORE or attempt == MAX_TRIALS:
            break

        try:
            reflection = await main_llm.ainvoke([
                SystemMessage(content=REFLECTION_PROMPT),
                HumanMessage(content=f"TASK: {task.instruction}\n\nYOUR ANSWER:\n{answer}\n\nJUDGE FEEDBACK:\n{verdict.reasoning}"),
            ])
        except Exception as e:
            print(f"  Trial {attempt}: reflection failed ({type(e).__name__}), keeping this answer.")
            break
        print(f"  Reflection: {reflection.text}")
        message += f"\n\nLESSON FROM YOUR LAST TRY (follow it):\n{reflection.text}"

    if messages:
        status, tools_used = status_from_messages(messages)
    else:
        status, tools_used = "error", []
    result = TaskResult(step=task.step, executor="recipe_finder_agent", instruction=task.instruction,
                        status=status, output=answer, tools_used=tools_used)
    return {"completed_tasks": [result], "current_step": state.current_step + 1}


# ============================================================
# Planner (Section 12), now allowed to reply directly
# ============================================================

PLANNER_PROMPT = """You are planner_agent, the planner for Umami, a multi-agent meal-planning assistant.
You are responsible for high-quality task decomposition. You don't answer cooking questions yourself, and you have no tools.

EXECUTORS YOU CAN ASSIGN
- recipe_finder_agent: finds real recipes from TheMealDB for one main ingredient the user has, and checks them against allergies, diet, dislikes, and time.
- cooking_researcher_agent: searches the web for ingredient substitutions, cooking techniques, and food storage or safety.
- grocery_budget_agent: totals the prices of items to buy and checks the total against the user's budget.

WHEN TO REPLY DIRECTLY INSTEAD OF PLANNING
Leave tasks empty and write a short direct_reply when:
- The request has nothing to do with food or cooking. Politely say you only help with food and meal planning.
- The request is too vague to act on, like "food" or "what should I eat?", and the perceived state and saved facts don't fill the gap. Ask one short question about what they have or what they feel like.
- The request contradicts itself in a way that changes what is safe or what they want, like vegan but real cheddar. Ask one short question about which one matters more.
In every other case, leave direct_reply empty and plan tasks.

HOW TO DECOMPOSE
- Return 1 to 3 tasks, numbered from step 1, in the order they should run.
- Each task goes to exactly one executor. Use each executor at most once, and only the executors the goal actually needs.
- Put recipe_finder_agent before grocery_budget_agent, because the budget step needs to know which extras to buy.
- Only assign grocery_budget_agent if the goal or user state gives real prices and a budget. Never plan a step that needs made-up prices.
- Write each instruction so it stands on its own: include the ingredients, allergies, diet, dislikes, time limit, prices, and budget that step needs. Executors cannot ask the user questions.
- Never add a step that breaks the user's allergies, diet, or dislikes.
- In reasoning, explain in one or two sentences why you split the goal this way."""

planner_agent = create_agent(model=helper_llm, tools=[], system_prompt=PLANNER_PROMPT,
                             response_format=Plan, name="planner_agent", checkpointer=False)


def build_planner_message(state: AppState) -> str:
    """Build the planner's input from AppState: the goal plus what we know about the user."""
    parts = [f"USER GOAL: {state.goal}"]
    if state.user_state:
        parts.append("PERCEIVED USER STATE (UmamiUserState JSON, empty fields left out):\n"
                     + state.user_state.model_dump_json(indent=2, exclude_defaults=True))
    if state.user_memories:
        parts.append("SAVED FACTS ABOUT THE USER:\n" + "\n".join(f"- {m}" for m in state.user_memories))
    return "\n\n".join(parts)


FALLBACK_QUESTION = "Could you tell me a bit more about what you have on hand and what you'd like to cook?"


async def planner_node(state: AppState) -> dict:
    """Ask planner_agent for a plan, or a direct reply, and store it in AppState."""
    response = await planner_agent.ainvoke({"messages": [{"role": "user", "content": build_planner_message(state)}]})
    plan = response["structured_response"]

    if plan.direct_reply and plan.direct_reply.strip():
        return {"plan": plan.model_copy(update={"tasks": []}), "current_step": 0}

    tasks = sorted(plan.tasks, key=lambda t: t.step)[:3]
    if not tasks:
        return {"plan": plan.model_copy(update={"tasks": [], "direct_reply": FALLBACK_QUESTION}), "current_step": 0}
    tasks = [t.model_copy(update={"step": i}) for i, t in enumerate(tasks, start=1)]
    return {"plan": plan.model_copy(update={"tasks": tasks}), "current_step": 0}


# ============================================================
# Startup, shutdown and finish (Section 13), with dislikes saved to memory
# ============================================================

def memory_key(text: str) -> str:
    """Turn a fact like 'tree nuts' into a snake_case key part like 'tree_nuts'."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


async def startup_node(state: AppState, runtime: Runtime) -> dict:
    """Perceive the input and load the user's memories into AppState."""
    if state.image_path:
        user_state = await perceive_kitchen_image(state.image_path, context_note=state.goal)
    else:
        user_state = await perceive_text(state.goal)

    memories = []
    if runtime.store is not None:
        try:
            saved = []
            for category in ("allergies_diet", "preferences"):
                saved += await runtime.store.asearch(("umami", state.user_id, category), limit=10)
            saved += await runtime.store.asearch(("umami", state.user_id), query=state.goal, limit=3)
            for item in saved:
                text = item.value.get("text")
                if text and text not in memories:
                    memories.append(text)
        except Exception as e:
            print(f"Memory read failed: {type(e).__name__}: {e}")

    return {"user_state": user_state, "user_memories": memories,
            "completed_tasks": [], "final_output": None, "replan_count": 0}


async def shutdown_node(state: AppState, runtime: Runtime) -> dict:
    """Save lasting facts (allergies, diets and dislikes) from this run to the store."""
    if runtime.store is None or state.user_state is None:
        return {}
    s = state.user_state
    facts = [("allergies_diet", f"{memory_key(a)}_allergy", f"The user is allergic to {a}.") for a in s.allergies]
    facts += [("allergies_diet", f"{memory_key(d)}_diet", f"The user follows this diet: {d}.") for d in s.dietary_restrictions]
    facts += [("preferences", f"dislikes_{memory_key(f)}", f"The user dislikes {f}.") for f in s.disliked_foods]

    for category, key, text in facts:
        value = {"text": text, "category": category, "saved_at": datetime.now(timezone.utc).isoformat()}
        try:
            await runtime.store.aput(("umami", state.user_id, category), key, value)
            print(f"Saved memory for {state.user_id}: {key} -> {text}")
        except Exception as e:
            print(f"Memory save failed for {key}: {type(e).__name__}: {e}")
    return {}


FINISH_PROMPT = """You are Umami's finish step. Combine the executor results into one final answer for the user.
Use only facts from the executor results. Do not invent recipes, prices, or ingredients.
Never mention internal tool errors, failed searches, or missing budget results.
Only include a section if it fits the request. Omit the budget section unless a budget or item prices were part of the request.
If the request is off-topic, politely decline and state that you only help with food and meal planning.
If the request is vague, contradictory, or impossible, state your assumptions or ask a short clarifying question, and still provide a practical safe option when food is involved.
Keep allergies, diets, and dislikes strict. Leave out anything in the results that breaks them, including saved dislikes."""


async def finish_node(state: AppState) -> dict:
    """Return the planner's direct reply, or combine the executor outputs into one final answer."""
    if state.plan and state.plan.direct_reply and not state.plan.tasks:
        return {"final_output": state.plan.direct_reply}
    results = "\n\n".join(f"Step {r.step} ({r.executor}, status {r.status}):\n{r.output}" for r in state.completed_tasks)
    message = build_planner_message(state) + "\n\nEXECUTOR RESULTS:\n" + results
    response = await helper_llm.ainvoke([SystemMessage(content=FINISH_PROMPT), HumanMessage(content=message)])
    return {"final_output": response.text}


# ============================================================
# Graph (Section 13)
# ============================================================

EXECUTOR_NODES = {
    "recipe_finder_agent": "recipe_finder_node",
    "cooking_researcher_agent": "cooking_researcher_node",
    "grocery_budget_agent": "grocery_budget_node",
}
ROUTES = list(EXECUTOR_NODES.values()) + ["finish_node"]


def route_next_step(state: AppState) -> str:
    """Go to the executor for the next task in the plan, or to finish_node when all are done."""
    if state.plan and state.current_step < len(state.plan.tasks):
        return EXECUTOR_NODES[state.plan.tasks[state.current_step].executor]
    return "finish_node"


def build_graph() -> StateGraph:
    g = StateGraph(AppState)
    g.add_node("startup_node", startup_node)
    g.add_node("planner_node", planner_node)
    g.add_node("recipe_finder_node", recipe_reflexion_node)
    g.add_node("cooking_researcher_node", cooking_researcher_node)
    g.add_node("grocery_budget_node", grocery_budget_node)
    g.add_node("finish_node", finish_node)
    g.add_node("shutdown_node", shutdown_node)

    g.add_edge(START, "startup_node")
    g.add_edge("startup_node", "planner_node")
    g.add_conditional_edges("planner_node", route_next_step, ROUTES)
    for node in EXECUTOR_NODES.values():
        g.add_conditional_edges(node, route_next_step, ROUTES)
    g.add_edge("finish_node", "shutdown_node")
    g.add_edge("shutdown_node", END)
    return g


# ============================================================
# Startup and one turn
# ============================================================

async def create_umami():
    """Start the MCP server, load its tools, connect to Neon, and compile the graph. Runs once."""
    global recipe_finder_agent, cooking_researcher_agent, grocery_budget_agent

    mcp_url = await start_mcp_server()
    async with MCPAdapter(mcp_url) as adapter:
        mcp_tools = await adapter.list_tools()
    print("MCP tools loaded:", [t.name for t in mcp_tools])
    tools_by_name = {t.name: t for t in mcp_tools}

    recipe_finder_agent = build_executor("recipe_finder_agent", main_llm, tools_by_name)
    cooking_researcher_agent = build_executor("cooking_researcher_agent", helper_llm, tools_by_name)
    grocery_budget_agent = build_executor("grocery_budget_agent", helper_llm, tools_by_name)

    # A pool that checks each connection before use, because Neon closes idle connections.
    pool = AsyncConnectionPool(
        conninfo=DATABASE_URL, min_size=1, max_size=5, open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        check=AsyncConnectionPool.check_connection,
    )
    await pool.open()
    store = AsyncPostgresStore(pool, index=MEMORY_INDEX)
    await store.setup()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    print("Neon store and checkpointer ready")

    return build_graph().compile(store=store, checkpointer=checkpointer)


async def ask_umami(app, goal: str, user_id: str, thread_id: str, image_path: Optional[str] = None) -> str:
    """Run one full turn of the graph and return Umami's final answer."""
    config = {"configurable": {"thread_id": thread_id}, "run_name": "umami_web", "metadata": {"user_id": user_id}}
    result = await app.ainvoke({"goal": goal, "user_id": user_id, "image_path": image_path}, config=config)
    return result.get("final_output") or "Sorry, I couldn't put an answer together. Please try again."
