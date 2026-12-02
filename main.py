from dotenv import load_dotenv

# Must run BEFORE importing our own modules: agents.py builds its LLM clients at
# import time and needs GROQ_API_KEY / GOOGLE_API_KEY to already be in the environment.
load_dotenv()

import os
import time
import traceback
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from database import initialize_database, save_user_profile, ping_database, UserNotFoundError
from orchestrator import execute_wellness_orchestration


# =========================================================
# 1. Initialize FastAPI Application & Lifespan Architecture
# =========================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting API Server and initializing cloud database...")
    initialize_database()  # raises on failure, so the server never starts half-broken
    yield
    print("🛑 Shutting down API Server cleanly...")


app = FastAPI(
    title="Managed Wellness Multi-Agent Platform API",
    description="Enterprise backend powering orchestrated fitness, yoga, and nutrition generation.",
    version="1.0.0",
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("FRONTEND_ORIGIN", "*").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"{request.method} {request.url.path} -> {response.status_code} in {elapsed_ms:.0f} ms")
    return response


# =========================================================
# 2. Pydantic Input Models
# =========================================================
class OnboardUserRequest(BaseModel):
    userId: str = Field(..., description="Unique identifier matching frontend state.")
    age: int = Field(..., ge=13, le=100)
    weight: float = Field(..., gt=30.0, description="Weight tracking parameter in kg.")
    injuries: Optional[str] = Field("None")
    goals: Optional[str] = Field("", description="Primary goals / focus mapped from onboarding.")


class ChatModel(BaseModel):
    user_id: str = Field(..., description="The registered User ID.")
    user_message: str = Field(..., description="The direct question or prompt from the user chat bar.")


# =========================================================
# 3. API Endpoints
# =========================================================
@app.get("/")
def read_root():
    return {"status": "healthy", "service": "wellness-agent-orchestrator"}


@app.get("/health/db")
def health_db():
    """Touches the database. Point an uptime pinger at this every ~4 minutes to keep
    both the server and the Neon compute awake."""
    try:
        ping_database()
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unreachable: {str(e)}")


@app.post("/api/save-profile", status_code=201)
def onboard_user(payload: OnboardUserRequest):
    try:
        save_user_profile(
            user_id=payload.userId,
            age=payload.age,
            weight=payload.weight,
            injuries=payload.injuries or "None",
            goals=payload.goals or "General Wellness",
        )
        return {
            "success": True,
            "message": f"Successfully registered/updated profile for user profile: {payload.userId}",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error during user onboarding: {str(e)}")


@app.post("/api/chat")
def generate_wellness_plan(payload: ChatModel):
    if not payload.user_message or not payload.user_message.strip():
        raise HTTPException(status_code=400, detail="user_message cannot be empty.")

    try:
        final_markdown_plan = execute_wellness_orchestration(
            user_id=payload.user_id,
            user_message=payload.user_message,
        )
        return {
            "success": True,
            "user_id": payload.user_id,
            "plan_markdown": final_markdown_plan,
        }
    except UserNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="No profile found for this user_id. Complete onboarding (/api/save-profile) first.",
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Orchestration failure during agent execution sequence: {str(e)}",
        )


# =========================================================
# Local Execution Entry Point
# =========================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    is_local = os.environ.get("ENV", "local") == "local"
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=is_local)
