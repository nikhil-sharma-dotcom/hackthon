"""
server/app.py — CustomerSupportEnv FastAPI server
"""
import os
from typing import Optional
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

try:
    from environment import CustomerSupportEnv, Action
    from tasks import TASKS
except ImportError:
    try:
        from ..environment import CustomerSupportEnv, Action
        from ..tasks import TASKS
    except ImportError:
        import sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from environment import CustomerSupportEnv, Action
        from tasks import TASKS


class ResetRequest(BaseModel):
    task_name: Optional[str] = "easy"

class StepRequest(BaseModel):
    task_name: Optional[str] = "easy"
    department: str
    priority: Optional[str] = None
    response_draft: Optional[str] = None


_envs: dict = {}
app = FastAPI(title="CustomerSupportEnv", version="1.0.0")


@app.get("/")
def root():
    return {"name": "customer-support-env", "tasks": list(TASKS.keys())}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/reset")
def reset(body: ResetRequest = None):
    task_name = (body.task_name if body else None) or "easy"
    try:
        env = CustomerSupportEnv(task_name=task_name)
        _envs[task_name] = env
        obs = env.reset()
        return {
            "observation": {
                "ticket_id":    obs.ticket_id,
                "ticket_text":  obs.ticket_text,
                "task_name":    obs.task_name,
                "instructions": obs.instructions,
            }
        }
    except Exception as e:
        return JSONResponse(status_code=400, content={"detail": str(e)})

@app.post("/step")
def step(body: StepRequest):
    task_name = body.task_name or "easy"
    if task_name not in _envs:
        return JSONResponse(status_code=400, content={"detail": "Call /reset first."})
    try:
        env = _envs[task_name]
        action = Action(
            department=body.department,
            priority=body.priority,
            response_draft=body.response_draft,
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
        return JSONResponse(status_code=400, content={"detail": str(e)})

@app.get("/state")
def state(task_name: str = "easy"):
    if task_name not in _envs:
        return JSONResponse(status_code=400, content={"detail": "Call /reset first."})
    return _envs[task_name].state()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
