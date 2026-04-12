"""
test_env.py — Unit tests for CustomerSupportEnv
Run: python3 test_env.py
"""
import sys
import os

# Mock pydantic if not installed
try:
    from pydantic import BaseModel
except ImportError:
    class BaseModel:
        def __init__(self, **kw):
            for k, v in kw.items(): setattr(self, k, v)
    class _M:
        BaseModel = BaseModel
    sys.modules['pydantic'] = _M()

from tasks import TASKS, grade_easy, grade_medium, grade_hard, grade_expert, grade_master
from environment import CustomerSupportEnv, Action, Observation, Reward

PASS = 0
FAIL = 0

def check(name, condition, msg=""):
    global PASS, FAIL
    if condition:
        print(f"  [PASS] {name}")
        PASS += 1
    else:
        print(f"  [FAIL] {name}" + (f" — {msg}" if msg else ""))
        FAIL += 1

def section(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


# ── 1. Score range ─────────────────────────────────────────────────────────────
section("1. Score range — all graders return strictly (0, 1)")

for task_name, task in TASKS.items():
    for ticket in task["tickets"]:
        dept = ticket["expected_department"]
        pri  = ticket.get("expected_priority", "Low")
        a_correct = Action(department=dept, priority=pri,
                           response_draft="We sincerely apologize and will escalate this to our engineering team immediately.")
        a_wrong   = Action(department="General", priority="Low", response_draft="ok")

        for label, action in [("correct", a_correct), ("wrong", a_wrong)]:
            score, _ = task["grader"](ticket, action)
            check(
                f"{task_name}/{ticket['id']} [{label}] score={round(score,3)}",
                0 < score < 1,
                f"score {score} not in (0,1)"
            )


# ── 2. Correct > Wrong ────────────────────────────────────────────────────────
section("2. Correct answer scores higher than wrong answer")

for task_name, task in TASKS.items():
    ticket = task["tickets"][0]
    dept   = ticket["expected_department"]
    pri    = ticket.get("expected_priority", "Low")
    gold   = ticket.get("gold_response", "We apologize and will resolve this urgently.")

    a_correct = Action(department=dept, priority=pri, response_draft=gold)
    a_wrong   = Action(department="General", priority="Low", response_draft="ok")

    s_correct, _ = task["grader"](ticket, a_correct)
    s_wrong,   _ = task["grader"](ticket, a_wrong)
    check(
        f"{task_name}: correct({round(s_correct,3)}) > wrong({round(s_wrong,3)})",
        s_correct > s_wrong
    )


# ── 3. Environment API ────────────────────────────────────────────────────────
section("3. Environment API — reset / step / state / close")

for task_name in TASKS.keys():
    env = CustomerSupportEnv(task_name=task_name)

    # reset() returns Observation
    obs = env.reset()
    check(f"{task_name}: reset() returns Observation", isinstance(obs, Observation))
    check(f"{task_name}: obs.ticket_id non-empty", bool(obs.ticket_id))
    check(f"{task_name}: obs.ticket_text non-empty", bool(obs.ticket_text))
    check(f"{task_name}: obs.task_name correct", obs.task_name == task_name)

    # state() returns dict
    state = env.state()
    check(f"{task_name}: state() is dict", isinstance(state, dict))
    check(f"{task_name}: state has 'step' key", "step" in state)
    check(f"{task_name}: state has 'done' key", "done" in state)
    check(f"{task_name}: initial step==0", state["step"] == 0)
    check(f"{task_name}: initial done==False", state["done"] == False)

    # step() returns (obs, reward, done, info)
    ticket = TASKS[task_name]["tickets"][0]
    action = Action(
        department=ticket["expected_department"],
        priority=ticket.get("expected_priority", "Low"),
        response_draft="We apologize and will resolve this immediately."
    )
    obs2, reward, done, info = env.step(action)
    check(f"{task_name}: step() reward is Reward", isinstance(reward, Reward))
    check(f"{task_name}: reward.score in (0,1)", 0 < reward.score < 1)
    check(f"{task_name}: step increments counter", env.state()["step"] == 1)

    # close() doesn't crash
    try:
        env.close()
        check(f"{task_name}: close() runs without error", True)
    except Exception as e:
        check(f"{task_name}: close() runs without error", False, str(e))


# ── 4. Episode completion ──────────────────────────────────────────────────────
section("4. Episode completes after all tickets are stepped through")

for task_name in TASKS.keys():
    env  = CustomerSupportEnv(task_name=task_name)
    env.reset()
    tickets = TASKS[task_name]["tickets"]
    done = False
    for i, ticket in enumerate(tickets):
        action = Action(
            department=ticket["expected_department"],
            priority=ticket.get("expected_priority", "Low"),
            response_draft="Apologies, escalating this now."
        )
        _, _, done, _ = env.step(action)
    check(f"{task_name}: done=True after {len(tickets)} steps", done == True)
    check(f"{task_name}: state step == {len(tickets)}", env.state()["step"] == len(tickets))
    env.close()


# ── 5. Invalid department handling ────────────────────────────────────────────
section("5. Invalid department returns low score, doesn't crash")

for task_name in TASKS.keys():
    env = CustomerSupportEnv(task_name=task_name)
    env.reset()
    action = Action(department="INVALID_DEPT", priority="Low", response_draft="test")
    try:
        obs, reward, done, info = env.step(action)
        check(f"{task_name}: invalid dept doesn't crash", True)
        check(f"{task_name}: invalid dept score is float", isinstance(reward.score, float))
    except Exception as e:
        check(f"{task_name}: invalid dept doesn't crash", False, str(e))
    env.close()


# ── 6. Reset produces clean state ─────────────────────────────────────────────
section("6. Reset produces clean state (idempotent)")

for task_name in TASKS.keys():
    env = CustomerSupportEnv(task_name=task_name)
    env.reset()
    ticket = TASKS[task_name]["tickets"][0]
    env.step(Action(department=ticket["expected_department"],
                    priority=ticket.get("expected_priority","Low")))
    # Reset again
    obs2 = env.reset()
    state = env.state()
    check(f"{task_name}: step resets to 0", state["step"] == 0)
    check(f"{task_name}: done resets to False", state["done"] == False)
    check(f"{task_name}: obs ticket_id back to first", obs2.ticket_id == TASKS[task_name]["tickets"][0]["id"])
    env.close()


# ── 7. Partial credit (fuzzy dept matching) ───────────────────────────────────
section("7. Fuzzy department matching gives partial credit")

from tasks import _fuzzy_dept
check("Billing == Billing → 0.95", _fuzzy_dept("Billing", "Billing") >= 0.9)
check("Technical == Technical → 0.95", _fuzzy_dept("Technical", "Technical") >= 0.9)
check("General == General → 0.95", _fuzzy_dept("General", "General") >= 0.9)
check("Wrong dept → low score (<0.2)", _fuzzy_dept("Billing", "Technical") < 0.2)
check("Wrong dept → strictly > 0", _fuzzy_dept("General", "Billing") > 0)


# ── 8. Sentiment trajectory ───────────────────────────────────────────────────
section("8. Sentiment trajectory tracking")

from tasks import _sentiment_trajectory, _sentiment_score

# Trajectory tracks START→END sentiment decline (not absolute negativity)
declining = "Thank you for helping me before. But now this is terrible and unacceptable. I am furious and will dispute."
happy     = "Thank you so much! Great service. I really appreciate the help. Excellent experience."

check("Declining sentiment → high escalation likelihood (>0.5)", _sentiment_trajectory(declining) > 0.5)
check("Happy text → low escalation likelihood (<0.5)", _sentiment_trajectory(happy) < 0.5)
check("Sentiment score negative → < 0.4", _sentiment_score("frustrated terrible awful furious unacceptable worst") < 0.4)
check("Sentiment score happy → > 0.6", _sentiment_score(happy) > 0.6)


# ── 9. Task count ─────────────────────────────────────────────────────────────
section("9. Task registry integrity")

check("At least 3 tasks registered", len(TASKS) >= 3)
check("All 5 tasks present", all(t in TASKS for t in ["easy","medium","hard","expert","master"]))
for name, task in TASKS.items():
    check(f"{name}: has 'tickets' key", "tickets" in task)
    check(f"{name}: has 'grader' key", "grader" in task)
    check(f"{name}: has 'instructions' key", "instructions" in task)
    check(f"{name}: at least 3 tickets", len(task["tickets"]) >= 3)
    check(f"{name}: grader is callable", callable(task["grader"]))


# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  RESULTS: {PASS} passed, {FAIL} failed out of {PASS+FAIL} tests")
print(f"{'='*55}")
if FAIL == 0:
    print("  ALL TESTS PASSED")
else:
    print(f"  {FAIL} TEST(S) FAILED")
    sys.exit(1)
