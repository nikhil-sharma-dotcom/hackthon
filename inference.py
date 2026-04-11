"""
Inference Script — CustomerSupportEnv
======================================
Baseline agent that uses an LLM to route customer support tickets.
Uses OpenAI client with API_BASE_URL, MODEL_NAME, HF_TOKEN env vars.

STDOUT FORMAT (mandatory):
  [START] task=<task_name> env=customer-support-env model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import os
import json
import sys
from openai import OpenAI
from environment import CustomerSupportEnv
from tasks import TASKS

# ── Config from environment variables ────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME",   "meta-llama/Llama-3.3-70B-Instruct")
HF_TOKEN     = os.getenv("HF_TOKEN")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN,
)


def call_llm(system_prompt: str, user_message: str) -> str:
    """Call the LLM and return raw text response."""
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=256,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def parse_action(task_name: str, llm_response: str):
    """Parse LLM response into an Action dict."""
    from environment import Action

    text = llm_response.strip()

    # Try JSON first
    try:
        data = json.loads(text)
        return Action(
            department     = data.get("department", "General"),
            priority       = data.get("priority"),
            response_draft = data.get("response_draft"),
        )
    except Exception:
        pass

    # Fallback: keyword scan for department
    dept = "General"
    for d in ["Billing", "Technical", "General"]:
        if d.lower() in text.lower():
            dept = d
            break

    priority = None
    if task_name in ("medium", "hard"):
        for p in ["High", "Medium", "Low"]:
            if p.lower() in text.lower():
                priority = p
                break
        if priority is None:
            priority = "Medium"

    response_draft = None
    if task_name == "hard":
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        for line in lines:
            if len(line.split()) >= 6:
                response_draft = line
                break
        if not response_draft:
            response_draft = f"Thank you for contacting us, we will resolve your issue promptly."

    return Action(department=dept, priority=priority, response_draft=response_draft)


def build_system_prompt(task_name: str, instructions: str) -> str:
    if task_name == "easy":
        return (
            f"{instructions}\n\n"
            "Reply with ONLY a JSON object like:\n"
            '{"department": "Billing"}\n'
            "No explanation. Just JSON."
        )
    elif task_name == "medium":
        return (
            f"{instructions}\n\n"
            "Reply with ONLY a JSON object like:\n"
            '{"department": "Technical", "priority": "High"}\n'
            "No explanation. Just JSON."
        )
    else:  # hard
        return (
            f"{instructions}\n\n"
            "Reply with ONLY a JSON object like:\n"
            '{"department": "Billing", "priority": "High", '
            '"response_draft": "We sincerely apologize for the delay and are escalating your refund immediately."}\n'
            "No explanation. Just JSON."
        )


def run_task(task_name: str):
    """Run a full episode for one task and print mandatory stdout logs."""
    env     = CustomerSupportEnv(task_name=task_name)
    obs     = env.reset()
    done    = False
    step_n  = 0
    rewards = []
    last_error = None

    print(f"[START] task={task_name} env=customer-support-env model={MODEL_NAME}", flush=True)

    system_prompt = build_system_prompt(task_name, obs.instructions)

    while not done:
        user_msg = f"Ticket ID: {obs.ticket_id}\n\nTicket:\n{obs.ticket_text}"

        try:
            llm_response = call_llm(system_prompt, user_msg)
            action       = parse_action(task_name, llm_response)
            last_error   = None
        except Exception as e:
            last_error = str(e)
            from environment import Action
            action = Action(department="General", priority="Low",
                            response_draft="We will look into this.")

        obs, reward, done, info = env.step(action)

        step_n  += 1
        rewards.append(reward.score)

        action_str = f"dept={action.department}"
        if action.priority:
            action_str += f",priority={action.priority}"

        err_str = last_error if last_error else "null"
        print(
            f"[STEP]  step={step_n} action={action_str} "
            f"reward={reward.score:.2f} done={str(done).lower()} error={err_str}",
            flush=True
        )

    avg_score    = round(sum(rewards) / len(rewards), 2) if rewards else 0.0
    success      = avg_score >= 0.5
    rewards_str  = ",".join(f"{r:.2f}" for r in rewards)

    print(
        f"[END]   success={str(success).lower()} steps={step_n} "
        f"score={avg_score} rewards={rewards_str}",
        flush=True
    )

    env.close()
    return avg_score


def main():
    print("=" * 60, flush=True)
    print("CustomerSupportEnv — Baseline Inference", flush=True)
    print("=" * 60, flush=True)

    all_scores = {}
    for task_name in ["easy", "medium", "hard"]:
        print(f"\n--- Running task: {task_name} ---", flush=True)
        try:
            score = run_task(task_name)
            all_scores[task_name] = score
        except Exception as e:
            print(f"[END]   success=false steps=0 score=0.00 rewards=", flush=True)
            all_scores[task_name] = 0.0

    print("\n" + "=" * 60, flush=True)
    print("FINAL SCORES:", flush=True)
    for t, s in all_scores.items():
        print(f"  {t}: {s}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
