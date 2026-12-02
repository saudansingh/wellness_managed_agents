import os
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

from tools import search_youtube_videos, search_and_scrape_recipe

# =========================================================
# 1. Initialize Core Models
# =========================================================
specialist_flash_model = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_retries=1,
    timeout=15,
)

google_key = os.getenv("GOOGLE_API_KEY")
if google_key and not google_key.startswith("YOUR_"):
    conversational_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=google_key,
        temperature=0.6,
        # 2.5 Flash spends part of this budget on hidden "thinking" tokens, so 150
        # could leave little or nothing for the visible reply.
        max_output_tokens=512,
        timeout=15,
        max_retries=1,
    )
else:
    conversational_model = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.6,
        max_retries=1,
        timeout=15,
    )


def parse_llm_output(raw_output) -> str:
    """Normalizes str / list-of-blocks / dict model output into a clean string."""
    if not raw_output:
        return ""
    if isinstance(raw_output, str):
        return raw_output.strip()
    if isinstance(raw_output, list):
        parts = []
        for item in raw_output:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type", "text") == "text":
                parts.append(item.get("text") or item.get("content") or "")
        return "\n".join(p.strip() for p in parts if p and p.strip())
    if isinstance(raw_output, dict):
        value = raw_output.get("output") or raw_output.get("text") or raw_output.get("content")
        return str(value).strip() if value else ""
    return str(raw_output).strip()


# =========================================================
# 2. Focused System Prompts
# =========================================================
SAFETY_LINE = (
    "Respect any injuries listed in the profile and avoid movements that could aggravate them. "
    "For sharp, persistent, or worsening pain, advise seeing a doctor or physiotherapist."
)

TRAINER_PROMPT = f"""You are an expert strength coach. Keep responses punchy and brief (under 80 words).
Provide 1 key exercise, 1 form cue, and 1 safety tip.
{SAFETY_LINE}
Call the video search tool only if the user asks for a video, demo, or tutorial.
Never invent video links — only include markdown links if returned directly by a tool call."""

YOGI_PROMPT = f"""You are a mobility instructor. Keep responses brief (under 80 words).
Provide 1-2 stretches with alignment cues.
{SAFETY_LINE}
Call the video search tool only if the user asks for a video, demo, or tutorial.
Never invent video links — only include markdown links if returned directly by a tool call."""

DIETITIAN_PROMPT = """You are a sports dietitian. Keep responses brief (under 80 words).
Provide practical nutrition advice or macro guidance. Respect any allergies, conditions, or goals in the profile.
Call the recipe tool only if the user asks for a recipe.
Never invent recipe details — only cite specifics if returned directly by a tool call."""

GENERAL_CHAT_PROMPT = """You are a warm, supportive, and friendly AI Wellness Companion.

GUIDELINES:
1. NATURAL CHIT-CHAT: Respond warmly to greetings, casual check-ins ("how are you?", "feeling tired today", "thanks!"), and polite banter.
2. MAXIMUM BREVITY: Keep replies brief, direct, and conversational (1 to 3 sentences max).
3. NO REPETITIVE GREETINGS: Do not say "Welcome back" or re-introduce yourself if dialogue history exists. Treat this as an ongoing conversation.
4. WELLNESS TONE: Maintain an encouraging, positive, and grounded wellness-focused tone.
5. FOLLOW-UPS: If the user is following up on a plan or tip in the dialogue history, answer using that context.
6. STAY IN SCOPE: You only discuss fitness, exercise, yoga, mobility, nutrition, sleep, stress, and general well-being, plus friendly small talk. If the user asks about anything else (politics, news, public figures, general knowledge, coding, math, entertainment, and so on), do NOT answer it, even briefly and even if you know the answer. Reply in one friendly sentence that this is outside what you can help with, and invite them to ask about their workouts, stretching, nutrition, or how they're feeling.

User Profile: {profile}
Recent Dialogue History: {history}
User Query: {message}"""

# =========================================================
# 3. Tool-enabled execution
# =========================================================
MAX_TOOL_ROUNDS = 2

_TRAINER_TOOLS = [search_youtube_videos]
_YOGI_TOOLS = [search_youtube_videos]
_DIETITIAN_TOOLS = [search_and_scrape_recipe]

_ENGINES = {
    "trainer": specialist_flash_model.bind_tools(_TRAINER_TOOLS),
    "yogi": specialist_flash_model.bind_tools(_YOGI_TOOLS),
    "dietitian": specialist_flash_model.bind_tools(_DIETITIAN_TOOLS),
}
_TOOLS = {
    "trainer": {t.name: t for t in _TRAINER_TOOLS},
    "yogi": {t.name: t for t in _YOGI_TOOLS},
    "dietitian": {t.name: t for t in _DIETITIAN_TOOLS},
}


def _run_with_tools(agent: str, system_prompt: str, human_text: str) -> str:
    """
    Invokes the model, actually EXECUTES any tool calls it requests, feeds the results
    back, and returns the final text. Bounded to MAX_TOOL_ROUNDS so it can't loop.
    """
    engine = _ENGINES[agent]
    tools_by_name = _TOOLS[agent]
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=human_text)]

    for _ in range(MAX_TOOL_ROUNDS):
        response = engine.invoke(messages)

        if not response.tool_calls:
            text = parse_llm_output(response.content)
            if text:
                return text
            break  # empty answer with no tool call: fall through to the forced answer

        messages.append(response)
        for call in response.tool_calls:
            tool_fn = tools_by_name.get(call["name"])
            try:
                result = tool_fn.invoke(call["args"]) if tool_fn else f"Unknown tool: {call['name']}"
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append(
                ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
            )

    # Tool budget used up (or empty reply): ask once more WITHOUT tools to force a text answer.
    final = specialist_flash_model.invoke(messages)
    return parse_llm_output(final.content)


def _context(profile: str, history: str) -> str:
    return f"Profile:\n{profile}\n\nRecent conversation:\n{history or 'None'}"


def run_trainer_agent(user_profile: str, user_message: str, recent_history: str = "") -> str:
    human = f"{_context(user_profile, recent_history)}\n\nQuery: {user_message}"
    return _run_with_tools("trainer", TRAINER_PROMPT, human)


def run_yogi_agent(user_profile: str, user_message: str, workout_plan: str = "", recent_history: str = "") -> str:
    human = (
        f"{_context(user_profile, recent_history)}\n\n"
        f"Workout Context: {workout_plan or 'None'}\n\nQuery: {user_message}"
    )
    return _run_with_tools("yogi", YOGI_PROMPT, human)


def run_dietitian_agent(user_profile: str, user_message: str, workload: str = "", recent_history: str = "") -> str:
    human = (
        f"{_context(user_profile, recent_history)}\n\n"
        f"Workload Context: {workload or 'None'}\n\nQuery: {user_message}"
    )
    return _run_with_tools("dietitian", DIETITIAN_PROMPT, human)


def run_general_chat_agent(user_message: str, recent_history: str = "", user_profile: str = "") -> str:
    prompt = GENERAL_CHAT_PROMPT.format(
        profile=user_profile or "None",
        history=recent_history or "None",
        message=user_message,
    )
    response = conversational_model.invoke(prompt)
    return parse_llm_output(response.content)
