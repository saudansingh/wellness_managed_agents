import re
import traceback
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, START, END

from agents import (
    run_trainer_agent,
    run_yogi_agent,
    run_dietitian_agent,
    run_general_chat_agent,
)
from database import get_chat_context, save_chat_exchange, UserNotFoundError

# Compiled once at import time
TRAINER_RE = re.compile(
    r"\b(workout|exercise|gym|lift|bench|squat|deadlift|biceps|triceps|chest|legs|cardio|hiit|sets|reps|pushup|pullup|training|workout plan)\b",
    re.IGNORECASE,
)
YOGI_RE = re.compile(
    r"\b(yoga|stretch|stretching|mobility|flexibility|pose|asana|hamstring|hip opener|joint pain|lower back)\b",
    re.IGNORECASE,
)
DIETITIAN_RE = re.compile(
    r"\b(diet|nutrition|calories|protein|macros|meal|recipe|eat|food|carbs|fat|calorie|supplement)\b",
    re.IGNORECASE,
)

GREETINGS = {"hi", "hello", "hey", "good morning", "good evening", "good afternoon", "yo", "sup", "hi there", "hello there"}

HISTORY_TURNS = 4  # user/assistant exchanges (the DB layer fetches 2 rows per turn)
FALLBACK_REPLY = "Sorry, I couldn't put that together just now. Could you try asking again?"


def detect_specialists(message: str) -> List[str]:
    """Single source of truth for routing. Order matters: trainer runs first."""
    selected = []
    if TRAINER_RE.search(message):
        selected.append("trainer")
    if YOGI_RE.search(message):
        selected.append("yogi")
    if DIETITIAN_RE.search(message):
        selected.append("dietitian")
    return selected


# =========================================================
# 1. State Definition
# =========================================================
class WellnessState(TypedDict):
    user_id: str
    user_message: str
    user_profile: str
    recent_history: str
    required_agents: List[str]
    trainer_plan: str
    yogi_plan: str
    dietitian_plan: str
    final_output: str


# =========================================================
# 2. Graph Node Functions
# =========================================================
def _safe(label: str, fn, *args) -> str:
    """One failing specialist should not take down the others."""
    try:
        return fn(*args)
    except Exception:
        print(f"⚠️ {label} agent failed:")
        traceback.print_exc()
        return ""


def trainer_node(state: WellnessState) -> Dict[str, Any]:
    plan = _safe(
        "trainer", run_trainer_agent,
        state["user_profile"], state["user_message"], state["recent_history"],
    )
    return {"trainer_plan": plan}


def yogi_node(state: WellnessState) -> Dict[str, Any]:
    plan = _safe(
        "yogi", run_yogi_agent,
        state["user_profile"], state["user_message"], state["trainer_plan"], state["recent_history"],
    )
    return {"yogi_plan": plan}


def dietitian_node(state: WellnessState) -> Dict[str, Any]:
    plan = _safe(
        "dietitian", run_dietitian_agent,
        state["user_profile"], state["user_message"], state["trainer_plan"], state["recent_history"],
    )
    return {"dietitian_plan": plan}


def compile_plan_node(state: WellnessState) -> Dict[str, Any]:
    sections = []
    if state.get("trainer_plan"):
        sections.append(f"### 🏋️ Workout\n{state['trainer_plan']}")
    if state.get("yogi_plan"):
        sections.append(f"### 🧘 Yoga\n{state['yogi_plan']}")
    if state.get("dietitian_plan"):
        sections.append(f"### 🥗 Nutrition\n{state['dietitian_plan']}")
    return {"final_output": "\n\n".join(sections)}


NODE_MAP = {"trainer": "trainer_node", "yogi": "yogi_node", "dietitian": "dietitian_node"}


def entry_router(state: WellnessState) -> List[str]:
    """If the trainer is needed it goes FIRST so yogi/dietitian can read its plan.
    Otherwise the selected specialists run in parallel."""
    agents = state["required_agents"]
    if "trainer" in agents:
        return ["trainer_node"]
    return [NODE_MAP[a] for a in agents]


def after_trainer(state: WellnessState) -> List[str]:
    """Once the trainer is done, fan out to any other selected specialists in parallel."""
    remaining = [NODE_MAP[a] for a in state["required_agents"] if a != "trainer"]
    return remaining or ["compile_plan_node"]


# Build Graph (routing and context loading happen before invoke, so no extra nodes needed)
workflow = StateGraph(WellnessState)
workflow.add_node("trainer_node", trainer_node)
workflow.add_node("yogi_node", yogi_node)
workflow.add_node("dietitian_node", dietitian_node)
workflow.add_node("compile_plan_node", compile_plan_node)

workflow.add_conditional_edges(
    START,
    entry_router,
    {"trainer_node": "trainer_node", "yogi_node": "yogi_node", "dietitian_node": "dietitian_node"},
)
workflow.add_conditional_edges(
    "trainer_node",
    after_trainer,
    {"yogi_node": "yogi_node", "dietitian_node": "dietitian_node", "compile_plan_node": "compile_plan_node"},
)
workflow.add_edge("yogi_node", "compile_plan_node")
workflow.add_edge("dietitian_node", "compile_plan_node")
workflow.add_edge("compile_plan_node", END)

wellness_orchestrator = workflow.compile()


# =========================================================
# 3. Main Orchestration Logic
# =========================================================
def execute_wellness_orchestration(user_id: str, user_message: str) -> str:
    cleaned_message = user_message.strip()
    if not cleaned_message:
        return "How can I help you today?"

    # One DB checkout for profile + history. Raises if the user was never onboarded.
    profile, history = get_chat_context(user_id, turns=HISTORY_TURNS)
    if profile is None:
        raise UserNotFoundError(user_id)

    msg_lower = cleaned_message.lower().strip("!.,?")

    # 1. Simple greetings -> instant canned reply (0 LLM calls)
    if msg_lower in GREETINGS:
        if history:
            response = "Hey, great to see you back! How are you feeling today?"
        else:
            response = "Hello! I'm your wellness companion. How can I help you today?"
        save_chat_exchange(user_id, cleaned_message, response)
        return response

    # 2. Decide routing ONCE
    required_agents = detect_specialists(msg_lower)

    # 3. Casual conversation -> single fast LLM call
    if not required_agents:
        final_output = run_general_chat_agent(
            user_message=cleaned_message,
            recent_history=history,
            user_profile=profile,
        )
        if not final_output:
            return FALLBACK_REPLY  # not saved, so history never gets a dangling turn
        save_chat_exchange(user_id, cleaned_message, final_output)
        return final_output

    # 4. Specialist query -> graph
    initial_inputs: WellnessState = {
        "user_id": user_id,
        "user_message": cleaned_message,
        "user_profile": profile,
        "recent_history": history or "None",
        "required_agents": required_agents,
        "trainer_plan": "",
        "yogi_plan": "",
        "dietitian_plan": "",
        "final_output": "",
    }

    final_state = wellness_orchestrator.invoke(initial_inputs)
    final_output = final_state.get("final_output", "")

    if not final_output:
        return FALLBACK_REPLY  # every specialist failed or returned nothing; don't save

    save_chat_exchange(user_id, cleaned_message, final_output)
    return final_output
