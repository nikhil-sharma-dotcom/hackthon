"""
app.py — FastAPI HTTP server for CustomerSupportEnv
Exposes POST /reset, POST /step, GET /state as required by OpenEnv spec.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import uvicorn

from environment import CustomerSupportEnv, Action

app = FastAPI(title="CustomerSupportEnv", version="1.0.0")

# Global env instances per task
_envs: dict = {}


def get_env(task_name: str = "easy") -> CustomerSupportEnv:
    if task_name not in _envs:
        _envs[task_name] = CustomerSupportEnv(task_name=task_name)
    return _envs[task_name]


# ── Request/Response schemas ──────────────────────────────────────────────────

class ResetRequest(BaseModel):
    task_name: Optional[str] = "easy"

class StepRequest(BaseModel):
    task_name: Optional[str] = "easy"
    department: str
    priority: Optional[str] = None
    response_draft: Optional[str] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "customer-support-env",
        "version": "1.0.0",
        "tasks": ["easy", "medium", "hard"],
        "endpoints": ["/reset", "/step", "/state"],
    }


@app.post("/reset")
def reset(body: ResetRequest = None):
    task_name = (body.task_name if body else None) or "easy"
    try:
        env = CustomerSupportEnv(task_name=task_name)
        _envs[task_name] = env
        obs = env.reset()
        return {
            "observation": {
                "ticket_id":   obs.ticket_id,
                "ticket_text": obs.ticket_text,
                "task_name":   obs.task_name,
                "instructions": obs.instructions,
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(body: StepRequest):
    task_name = body.task_name or "easy"
    if task_name not in _envs:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    try:
        env    = _envs[task_name]
        action = Action(
            department     = body.department,
            priority       = body.priority,
            response_draft = body.response_draft,
        )
        obs, reward, done, info = env.step(action)
        return {
            "observation": {
                "ticket_id":    obs.ticket_id,
                "ticket_text":  obs.ticket_text,
                "task_name":    obs.task_name,
                "instructions": obs.instructions,
            },
            "reward":   reward.score,
            "feedback": reward.feedback,
            "done":     done,
            "info":     info,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/state")
def state(task_name: str = "easy"):
    if task_name not in _envs:
        raise HTTPException(status_code=400, detail="Call /reset first.")
    return _envs[task_name].state()


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
