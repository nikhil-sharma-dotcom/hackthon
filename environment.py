"""
CustomerSupportEnv - OpenEnv compliant environment

THE TWIST: Sentiment-Aware Escalation
  This environment tracks customer anger level and repeat-complaint history.
  The correct routing decision depends not just on the issue type but on HOW
  the customer is expressing it. A furious repeat customer with a minor billing
  question should be treated differently from a polite first-timer with the same issue.

  This makes the environment non-trivial for keyword-based agents and genuinely
  tests whether a model can read emotional tone to make contextually correct decisions.
"""

from pydantic import BaseModel
from typing import Optional, List
from tasks import TASKS


# ── Typed Models (required by OpenEnv spec) ──────────────────────────────────

class Observation(BaseModel):
    ticket_id:       str
    ticket_text:     str
    task_name:       str
    instructions:    str
    # Sentiment context exposed to the agent (the twist)
    anger_level:     int    # 1 (calm) – 5 (furious)
    repeat_customer: bool   # Has this customer complained before?
    tickets_seen:    int    # How many tickets processed so far this episode

class Action(BaseModel):
    department:      str                   # "Billing", "Technical", "General"
    priority:        Optional[str] = None  # "Low", "Medium", "High"
    response_draft:  Optional[str] = None  # one-line tone-matched reply (hard only)

class Reward(BaseModel):
    score:    float   # 0.0 – 1.0
    feedback: str


# ── Environment ───────────────────────────────────────────────────────────────

class CustomerSupportEnv:
    """
    OpenEnv-compliant customer support ticket routing environment.

    What makes this non-trivial:
      - Observations include anger_level (1-5) and repeat_customer flag
      - Medium task: correct priority depends on sentiment, not just issue type
      - Hard task: response_draft is graded on tone-matching (urgent vs empathetic
        vs friendly), so generic boilerplate responses score near zero
      - Episode state tracks cumulative context across tickets
    """

    VALID_DEPARTMENTS = {"Billing", "Technical", "General"}
    VALID_PRIORITIES  = {"Low", "Medium", "High"}

    def __init__(self, task_name: str = "easy"):
        if task_name not in TASKS:
            raise ValueError(f"Unknown task '{task_name}'. Choose from: {list(TASKS.keys())}")
        self.task_name   = task_name
        self.task        = TASKS[task_name]
        self._step_count = 0
        self._done       = False
        self._last_reward: Optional[float] = None
        self._current_ticket_idx = 0
        self._cumulative_anger   = 0   # tracks session-wide anger for future extensions

    # ── reset() ──────────────────────────────────────────────────────────────
    def reset(self) -> Observation:
        self._step_count         = 0
        self._done               = False
        self._last_reward        = None
        self._current_ticket_idx = 0
        self._cumulative_anger   = 0
        return self._make_observation()

    # ── step() ───────────────────────────────────────────────────────────────
    def step(self, action: Action):
        """
        Process one action.
        Returns: (observation, reward, done, info)
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new one.")

        if action.department not in self.VALID_DEPARTMENTS:
            reward = Reward(score=0.0, feedback=f"Invalid department '{action.department}'.")
            return self._make_observation(), reward, True, {"error": "invalid_department"}

        ticket = self.task["tickets"][self._current_ticket_idx]

        # Track cumulative anger across the session
        self._cumulative_anger += ticket.get("anger_level", 1)

        score, feedback = self.task["grader"](ticket, action)

        reward            = Reward(score=round(score, 2), feedback=feedback)
        self._last_reward = score
        self._step_count += 1

        self._current_ticket_idx += 1
        done = self._current_ticket_idx >= len(self.task["tickets"])
        if done:
            self._done = True

        next_obs = self._make_observation()
        return next_obs, reward, self._done, {
            "anger_level":       ticket.get("anger_level", 1),
            "repeat_customer":   ticket.get("repeat_customer", False),
            "cumulative_anger":  self._cumulative_anger,
        }

    # ── state() ──────────────────────────────────────────────────────────────
    def state(self) -> dict:
        return {
            "task_name":        self.task_name,
            "step":             self._step_count,
            "done":             self._done,
            "last_reward":      self._last_reward,
            "ticket_idx":       self._current_ticket_idx,
            "total_tickets":    len(self.task["tickets"]),
            "cumulative_anger": self._cumulative_anger,
        }

    # ── close() ──────────────────────────────────────────────────────────────
    def close(self):
        pass

    # ── helpers ──────────────────────────────────────────────────────────────
    def _make_observation(self) -> Observation:
        idx    = min(self._current_ticket_idx, len(self.task["tickets"]) - 1)
        ticket = self.task["tickets"][idx]
        return Observation(
            ticket_id       = ticket["id"],
            ticket_text     = ticket["text"],
            task_name       = self.task_name,
            instructions    = self.task["instructions"],
            anger_level     = ticket.get("anger_level", 1),
            repeat_customer = ticket.get("repeat_customer", False),
            tickets_seen    = self._step_count,
        )

    @staticmethod
    def list_tasks() -> List[str]:
        return list(TASKS.keys())
