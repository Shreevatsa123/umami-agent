# Umami.ai on Render

Umami.ai is the multi-agent meal planner I built across MSAI 633 Projects 1-5. This repo runs it as a web chat app on Render, with memory in a Neon Postgres database.

## Files

| File | What it does |
| :--- | :--- |
| `app.py` | The Gradio chat page. Each user types a name, which becomes their memory id. |
| `umami_core.py` | The system from my Project 5 notebook: perception, the MCP tool server, the planner, three executors (with Reflexion on the recipe finder), the finish step, and memory. |
| `requirements.txt` | Python packages. The main versions match the ones my notebook ran on in Colab. |
| `.python-version` | Tells Render to use Python 3.13, the same as Colab. |

## How a message flows

1. `startup_node` reads the message (or fridge photo) with Gemini and loads the user's saved allergies, diets and dislikes from Neon.
2. `planner_node` either plans 1-3 tasks or, for off-topic, too-vague or contradictory requests, replies directly with a decline or one question.
3. The executors run in plan order. Each one calls a single tool through my MCP server: TheMealDB recipes, DuckDuckGo search, or the budget calculator.
4. `finish_node` combines the results into one answer.
5. `shutdown_node` saves new allergies, diets and dislikes to Neon.

## Models

- Perception and memory embeddings: Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- Recipe finder and its self-reflection: Groq `openai/gpt-oss-120b`
- Planner, researcher, budget executor and finish step: Groq `openai/gpt-oss-20b`
- Reflexion evaluator: Groq `qwen/qwen3.8-27b`

I moved most of the work to Groq because one request makes about 8-10 LLM calls, and Gemini's free tier only allows about 20 a day per model.

## Changes from my notebook

- Secrets come from environment variables on Render. None are in this repo.
- Memory is in Neon instead of Colab's Postgres and a SQLite file on Google Drive.
- Three fixes from my evaluation: dislikes are saved to memory, the planner can reply directly instead of forcing recipe searches, and the Reflexion evaluator only judges the recipe step on its own job.

## Environment variables (set on Render, never committed)

| Name | Value |
| :--- | :--- |
| `GOOGLE_API_KEY` | Gemini API key |
| `GROQ_API_KEY` | Groq API key |
| `DATABASE_URL` | Neon connection string |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Optional, for LangSmith traces |

Model names can be changed without editing code with `PERCEPTION_MODEL`, `MAIN_MODEL`, `HELPER_MODEL` and `EVALUATOR_MODEL`.

## Render settings

- Web Service, Python, Free instance
- Build command: `pip install -r requirements.txt`
- Start command: `python app.py`

The free instance sleeps after 15 minutes without traffic, so the first message after that takes a minute or two. Memory is safe in Neon while it sleeps.
