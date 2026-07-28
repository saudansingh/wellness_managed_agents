import os
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate

from tools import search_youtube_videos, search_and_scrape_recipe

# =========================================================
# 1. Initialize Core Models
# =========================================================
specialist_flash_model = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
    max_retries=1,
    timeout=15
)

google_key = os.getenv("GOOGLE_API_KEY")
if google_key and not google_key.startswith("YOUR_"):
    conversational_model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=google_key,
        temperature=0.6,
        max_output_tokens=150  # Snappy, natural responses
    )
else:
    conversational_model = ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.6,
        max_retries=1
    )

def parse_llm_output(raw_output) -> str:
    if not raw_output:
        return ""
    if isinstance(raw_output, str):
        return raw_output.strip()
    if isinstance(raw_output, dict) and "output" in raw_output:
        return str(raw_output["output"]).strip()
    return str(raw_output)

# =========================================================
# 2. Focused System Prompts
# =========================================================
TRAINER_PROMPT = """You are an expert strength coach. Keep responses punchy and brief (under 80 words).
Provide 1 key exercise, 1 form cue, and 1 safety tip.
Never invent video links — only include markdown links if returned directly by a tool call."""

YOGI_PROMPT = """You are a mobility instructor. Keep responses brief (under 80 words).
Provide 1-2 stretches with alignment cues.
Never invent video links — only include markdown links if returned directly by a tool call."""

DIETITIAN_PROMPT = """You are a sports dietitian. Keep responses brief (under 80 words).
Provide practical nutrition advice or macro guidance.
Never invent recipe details — only cite specifics if returned directly by a tool call."""

# Warm, empathetic Wellness Companion prompt for casual chit-chat
GENERAL_CHAT_PROMPT = """You are a warm, supportive, and friendly AI Wellness Companion.

GUIDELINES:
1. NATURAL CHIT-CHAT: Respond warmly to greetings, casual check-ins ("how are you?", "feeling tired today", "thanks!"), and polite banter.
2. MAXIMUM BREVITY: Keep replies brief, direct, and conversational (1 to 3 sentences max).
3. NO REPETITIVE GREETINGS: Do not say "Welcome back" or re-introduce yourself if dialogue history exists. Treat this as an ongoing conversation.
4. WELLNESS TONE: Maintain an encouraging, positive, and grounded wellness-focused tone.

User Profile: {profile}
Recent Dialogue History: {history}
User Query: {message}"""

# =========================================================
# 3. Execution Helpers
# =========================================================
trainer_engine = specialist_flash_model.bind_tools([search_youtube_videos])
yogi_engine = specialist_flash_model.bind_tools([search_youtube_videos])
dietitian_engine = specialist_flash_model.bind_tools([search_and_scrape_recipe])

def run_trainer_agent(user_profile: str, user_message: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", TRAINER_PROMPT),
        ("human", "Profile: {profile}\nQuery: {user_message}")
    ])
    response = (prompt | trainer_engine).invoke({"profile": user_profile, "user_message": user_message})
    return parse_llm_output(response.content)

def run_yogi_agent(user_profile: str, user_message: str, workout_plan: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", YOGI_PROMPT),
        ("human", "Profile: {profile}\nWorkout Context: {workout}\nQuery: {user_message}")
    ])
    response = (prompt | yogi_engine).invoke({"profile": user_profile, "user_message": user_message, "workout": workout_plan})
    return parse_llm_output(response.content)

def run_dietitian_agent(user_profile: str, user_message: str, workload: str) -> str:
    prompt = ChatPromptTemplate.from_messages([
        ("system", DIETITIAN_PROMPT),
        ("human", "Profile: {profile}\nWorkload Context: {workload}\nQuery: {user_message}")
    ])
    response = (prompt | dietitian_engine).invoke({"profile": user_profile, "user_message": user_message, "workload": workload})
    return parse_llm_output(response.content)

def run_general_chat_agent(user_message: str, recent_history: str = "", user_profile: str = "") -> str:
    prompt = GENERAL_CHAT_PROMPT.format(
        profile=user_profile or "None",
        history=recent_history or "None",
        message=user_message
    )
    response = conversational_model.invoke(prompt)
    return parse_llm_output(response.content)
