"""
Inference Script — CustomerSupportEnv (Sentiment-Aware Edition)
===============================================================
Baseline agent that uses an LLM to route customer support tickets.
Now passes anger_level and repeat_customer context to the model.

STDOUT FORMAT (mandatory):
  [START] task=<task_name> env=customer-support-env model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>
"""

import os
import json
from openai import OpenAI
from environment import CustomerSupportEnv
from tasks import TASKS

# ── Config from environment variables ────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "<your-active-endpoint>")
MODEL_NAME   = os.getenv("MODEL_NAME",   "<your-active-model>")
HF_TOKEN     = os.getenv("HF_TOKEN",     "")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN or "dummy-key",
)


def call_llm(system_prompt: str, user_message: str) -> str:
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_message},
        ],
        max_tokens=300,
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def parse_action(task_name: str, llm_response: str):
    from environment import Action

    text = llm_response.strip()

    try:
        data = json.loads(text)
        return Action(
            department     = data.get("department", "General"),
            priority       = data.get("priority"),
            response_draft = data.get("response_draft"),
        )
    except Exception:
        pass

    # Fallback: keyword scan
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
            response_draft = "We sincerely apologize and are escalating your issue immediately."

    return Action(department=dept, priority=priority, response_draft=response_draft)


def build_system_prompt(task_name: str, instructions: str) -> str:
    if task_name == "easy":
        return (
            f"{instructions}\n\n"
            "Reply with ONLY a JSON object:\n"
            '{"department": "Billing"}\n'
            "No explanation. Just JSON."
        )
    elif task_name == "medium":
        return (
            f"{instructions}\n\n"
            "You will receive the ticket text, the customer's anger level (1=calm, 5=furious), "
            "and whether they are a repeat customer.\n"
            "Use ALL of this context to determine the correct priority — "
            "a repeat angry customer with a minor issue should be escalated.\n\n"
            "Reply with ONLY a JSON object:\n"
            '{"department": "Technical", "priority": "High"}\n'
            "No explanation. Just JSON."
        )
    else:  # hard
        return (
            f"{instructions}\n\n"
            "You will receive the ticket, anger level, and repeat-customer flag.\n"
            "Your response_draft MUST match the customer's emotional state:\n"
            "  - anger 4-5 → urgent, owning language: 'I am personally escalating this immediately.'\n"
            "  - anger 3   → empathetic: 'I completely understand your frustration and will look into this.'\n"
            "  - anger 1-2 → friendly: 'Happy to help — let me look into this for you!'\n"
            "Generic responses like 'Thank you for contacting us' score near zero.\n\n"
            "Reply with ONLY a JSON object:\n"
            '{"department": "Billing", "priority": "High", '
            '"response_draft": "I sincerely apologize and am personally escalating your refund right now."}\n'
            "No explanation. Just JSON."
        )


def build_user_message(obs) -> str:
    """Build the user message including sentiment context."""
    anger_desc = {1: "Calm", 2: "Slightly frustrated", 3: "Frustrated",
                  4: "Very angry", 5: "Furious"}.get(obs.anger_level, "Unknown")

    lines = [
        f"Ticket ID: {obs.ticket_id}",
        f"",
        f"Ticket Text:",
        f"{obs.ticket_text}",
        f"",
        f"Customer Context:",
        f"  Anger Level: {obs.anger_level}/5 ({anger_desc})",
        f"  Repeat Customer: {'Yes — has complained before' if obs.repeat_customer else 'No — first contact'}",
        f"  Tickets processed this session: {obs.tickets_seen}",
    ]
    return "\n".join(lines)


def run_task(task_name: str):
    env   = CustomerSupportEnv(task_name=task_name)
    obs   = env.reset()
    done  = False
    step_n = 0
    rewards = []
    last_error = None

    print(f"[START] task={task_name} env=customer-support-env model={MODEL_NAME}", flush=True)

    system_prompt = build_system_prompt(task_name, obs.instructions)

    while not done:
        user_msg = build_user_message(obs)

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

        step_n += 1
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

    avg_score   = round(sum(rewards) / len(rewards), 2) if rewards else 0.0
    success     = avg_score >= 0.5
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)

    print(
        f"[END]   success={str(success).lower()} steps={step_n} "
        f"score={avg_score} rewards={rewards_str}",
        flush=True
    )

    env.close()
    return avg_score


def main():
    print("=" * 60, flush=True)
    print("CustomerSupportEnv — Sentiment-Aware Baseline", flush=True)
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
