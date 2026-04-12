"""
tasks.py — CustomerSupportEnv
5 tasks: easy → medium → hard → expert → master
All scores strictly in (0.01, 0.99)
Novel mechanic: Sentiment Trajectory Tracking
"""

from typing import Optional

# ── Score helpers ─────────────────────────────────────────────────────────────

def _clamp(score: float) -> float:
    return max(0.01, min(0.99, float(round(score, 4))))

def _fuzzy_dept(got: str, expected: str) -> float:
    """Partial credit for department — semantic similarity via keyword overlap."""
    GROUPS = {
        "Billing":   ["billing", "payment", "invoice", "charge", "refund", "money", "cost", "price"],
        "Technical": ["technical", "tech", "bug", "error", "crash", "api", "code", "login", "access"],
        "General":   ["general", "info", "question", "hours", "location", "discount", "upgrade", "plan"],
    }
    if got == expected:
        return 0.95
    got_words    = set(GROUPS.get(got, [got.lower()]))
    exp_words    = set(GROUPS.get(expected, [expected.lower()]))
    overlap      = len(got_words & exp_words)
    if overlap > 0:
        return 0.45   # semantically adjacent
    return 0.05

def _sentiment_score(text: str) -> float:
    """Simple rule-based sentiment: returns 0.0 (negative) to 1.0 (positive)."""
    positive = ["thank","great","happy","pleased","appreciate","wonderful","excellent","good","resolved","helpful"]
    negative = ["urgent","angry","frustrated","terrible","awful","unacceptable","worst","disgusted","furious","disappointed"]
    t = text.lower()
    pos = sum(1 for w in positive if w in t)
    neg = sum(1 for w in negative if w in t)
    total = pos + neg
    if total == 0:
        return 0.5
    return pos / total

def _keyword_coverage(draft: str, keywords: list) -> float:
    d = draft.lower()
    hits = sum(1 for kw in keywords if kw.lower() in d)
    return hits / max(len(keywords), 1)

def _semantic_sim(response: str, gold: str) -> float:
    """
    LLM-as-a-Judge style semantic similarity via word overlap (Jaccard).
    Falls back gracefully — no external model needed at grading time.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb   = model.encode([response, gold], convert_to_tensor=True)
        sim   = float(util.cos_sim(emb[0], emb[1]))
        return max(0.0, min(1.0, sim))
    except Exception:
        # Jaccard fallback
        r_words = set(response.lower().split())
        g_words = set(gold.lower().split())
        if not r_words or not g_words:
            return 0.0
        return len(r_words & g_words) / len(r_words | g_words)


# ── EASY TASK (with fuzzy partial credit) ─────────────────────────────────────

EASY_TICKETS = [
    {"id": "E001", "text": "Hi, I was charged twice for my subscription this month. Please help!", "expected_department": "Billing"},
    {"id": "E002", "text": "I cannot log into my account. The app keeps crashing on startup.", "expected_department": "Technical"},
    {"id": "E003", "text": "What are your business hours and where are your offices located?", "expected_department": "General"},
    {"id": "E004", "text": "My invoice shows a wrong amount. I need a refund immediately.", "expected_department": "Billing"},
    {"id": "E005", "text": "The API integration keeps returning 500 errors on our end.", "expected_department": "Technical"},
]

def grade_easy(ticket: dict, action) -> tuple:
    score    = _fuzzy_dept(action.department, ticket["expected_department"])
    correct  = ticket["expected_department"]
    if score >= 0.9:
        fb = "Correct! Routed to " + correct + "."
    elif score >= 0.4:
        fb = "Partial credit — semantically adjacent. Expected '" + correct + "', got '" + action.department + "'."
    else:
        fb = "Wrong. Expected '" + correct + "', got '" + action.department + "'."
    return _clamp(score), fb


# ── MEDIUM TASK ───────────────────────────────────────────────────────────────

MEDIUM_TICKETS = [
    {"id": "M001", "text": "URGENT: Our entire payment system is down. No transactions going through!", "expected_department": "Billing", "expected_priority": "High"},
    {"id": "M002", "text": "Just wondering if you have a student discount available.", "expected_department": "General", "expected_priority": "Low"},
    {"id": "M003", "text": "The dashboard is loading slowly sometimes but works eventually.", "expected_department": "Technical", "expected_priority": "Medium"},
    {"id": "M004", "text": "I was billed for a plan I cancelled 3 months ago. This keeps happening!", "expected_department": "Billing", "expected_priority": "High"},
    {"id": "M005", "text": "Could you update my email address in your records when you get a chance?", "expected_department": "General", "expected_priority": "Low"},
]

def grade_medium(ticket: dict, action) -> tuple:
    dept_score     = _fuzzy_dept(action.department, ticket["expected_department"])
    priority_ok    = action.priority == ticket["expected_priority"]
    priority_score = 0.95 if priority_ok else 0.05
    total          = (dept_score * 0.6) + (priority_score * 0.4)
    exp_dept = ticket.get("expected_department", "")
    exp_pri  = ticket.get("expected_priority", "")
    fb = (
        "Dept: " + ("OK" if dept_score > 0.9 else "~ (" + exp_dept + ")") + " | " +
        "Priority: " + ("OK" if priority_ok else "WRONG (expected " + exp_pri + ")")
    )
    return _clamp(total), fb


# ── HARD TASK (LLM-as-Judge + semantic scoring) ───────────────────────────────

HARD_TICKETS = [
    {
        "id": "H001",
        "text": "I've been waiting 2 weeks for my refund and nobody has responded to my emails!",
        "expected_department": "Billing",
        "expected_priority": "High",
        "key_words": ["refund", "apolog", "escalat", "urgent", "resolve"],
        "gold_response": "We sincerely apologize for the delay — your refund case has been escalated to our billing team and we will resolve this within 24 hours.",
    },
    {
        "id": "H002",
        "text": "Your mobile app crashes every time I try to upload a file. I have a demo tomorrow!",
        "expected_department": "Technical",
        "expected_priority": "High",
        "key_words": ["crash", "upload", "fix", "engineer", "priorit", "apolog"],
        "gold_response": "We apologize for the inconvenience — this crash has been escalated to our engineering team as a priority and we are working on an urgent fix.",
    },
    {
        "id": "H003",
        "text": "I'd like to know more about upgrading to the enterprise plan.",
        "expected_department": "General",
        "expected_priority": "Medium",
        "key_words": ["enterprise", "upgrade", "plan", "team", "contact", "happy"],
        "gold_response": "We'd be happy to help you explore the enterprise plan — please expect our team to reach out within one business day with detailed pricing and options.",
    },
    {
        "id": "H004",
        "text": "None of my team members can access the shared workspace since yesterday.",
        "expected_department": "Technical",
        "expected_priority": "High",
        "key_words": ["access", "workspace", "team", "fix", "engineer", "priorit"],
        "gold_response": "We apologize for the workspace access issue — our engineering team has been notified and is actively investigating to restore access as soon as possible.",
    },
    {
        "id": "H005",
        "text": "I accidentally deleted my account data. Is there a way to recover it?",
        "expected_department": "Technical",
        "expected_priority": "High",
        "key_words": ["recover", "data", "backup", "engineer", "assist", "apolog"],
        "gold_response": "We understand how stressful data loss can be — our engineering team will investigate recovery options from backups and will be in touch within 2 hours.",
    },
]

def grade_hard(ticket: dict, action) -> tuple:
    dept_score     = _fuzzy_dept(action.department, ticket["expected_department"])
    priority_score = 0.95 if action.priority == ticket["expected_priority"] else 0.05

    # Response quality: keyword coverage + semantic similarity to gold
    response_score = 0.05
    if action.response_draft and len(action.response_draft.strip()) > 5:
        kw_score  = _keyword_coverage(action.response_draft, ticket["key_words"])
        sem_score = _semantic_sim(action.response_draft, ticket["gold_response"])
        length_ok = len(action.response_draft.split()) >= 8
        response_score = (kw_score * 0.4) + (sem_score * 0.45) + (0.15 if length_ok else 0.0)
        response_score = max(0.05, response_score)

    total = (dept_score * 0.35) + (priority_score * 0.3) + (response_score * 0.35)
    exp_dept = ticket.get("expected_department", "")
    exp_pri  = ticket.get("expected_priority", "")
    fb = (
        "Dept: " + ("OK" if dept_score > 0.9 else "~ (" + exp_dept + ")") + " | " +
        "Priority: " + ("OK" if priority_score > 0.9 else "WRONG expected " + exp_pri) + " | " +
        "Response: " + str(round(response_score, 2)) + " | Total: " + str(round(total, 2))
    )
    return _clamp(total), fb


# ── EXPERT TASK — Multi-Turn Conversation Handling ────────────────────────────
# Agent sees a conversation thread (multiple messages) and must route + summarise
# the core issue + suggest next action.

EXPERT_TICKETS = [
    {
        "id": "X001",
        "text": (
            "[Turn 1 - Customer] I signed up last week but still haven't received my welcome email.\n"
            "[Turn 2 - Agent] I've resent the email. Please check your spam folder.\n"
            "[Turn 3 - Customer] I checked — it's not there. I also can't reset my password now."
        ),
        "expected_department": "Technical",
        "expected_priority": "High",
        "core_issue_keywords": ["email", "password", "account", "access", "resend"],
        "next_action_keywords": ["escalat", "engineer", "manual", "verify", "account"],
        "gold_response": "Escalate to technical team for manual account verification and password reset — customer has not received emails after multiple attempts.",
    },
    {
        "id": "X002",
        "text": (
            "[Turn 1 - Customer] I was overcharged last month.\n"
            "[Turn 2 - Agent] I've reviewed your account and will process a refund.\n"
            "[Turn 3 - Customer] It's been 10 days and I still see the charge on my card."
        ),
        "expected_department": "Billing",
        "expected_priority": "High",
        "core_issue_keywords": ["refund", "overcharg", "charge", "card", "payment"],
        "next_action_keywords": ["escalat", "finance", "urgent", "process", "confirm"],
        "gold_response": "Escalate urgently to billing/finance team — refund was promised 10 days ago but has not appeared, customer is losing trust.",
    },
    {
        "id": "X003",
        "text": (
            "[Turn 1 - Customer] Your integration with Slack stopped working.\n"
            "[Turn 2 - Agent] We're investigating. Can you share your workspace ID?\n"
            "[Turn 3 - Customer] Here it is: WS-4821. It's been broken for 3 days now."
        ),
        "expected_department": "Technical",
        "expected_priority": "High",
        "core_issue_keywords": ["slack", "integration", "workspace", "broken", "api"],
        "next_action_keywords": ["engineer", "investigate", "workspace", "escalat", "priorit"],
        "gold_response": "Escalate to engineering with workspace ID WS-4821 — Slack integration has been broken 3 days, customer has already provided required info.",
    },
    {
        "id": "X004",
        "text": (
            "[Turn 1 - Customer] How do I add more users to my plan?\n"
            "[Turn 2 - Agent] You can do this from Settings > Team > Invite.\n"
            "[Turn 3 - Customer] I don't see that option. Maybe it's a plan limitation?"
        ),
        "expected_department": "General",
        "expected_priority": "Medium",
        "core_issue_keywords": ["plan", "users", "upgrade", "settings", "team"],
        "next_action_keywords": ["upgrade", "plan", "sales", "limit", "team"],
        "gold_response": "Route to sales/general — customer may need a plan upgrade to add more users, connect them with our team options.",
    },
    {
        "id": "X005",
        "text": (
            "[Turn 1 - Customer] I want to cancel my subscription.\n"
            "[Turn 2 - Agent] I'm sorry to hear that. May I ask why?\n"
            "[Turn 3 - Customer] It's too expensive and I'm not using half the features."
        ),
        "expected_department": "Billing",
        "expected_priority": "Medium",
        "core_issue_keywords": ["cancel", "subscription", "expensive", "features", "price"],
        "next_action_keywords": ["retention", "discount", "downgrade", "plan", "offer"],
        "gold_response": "Route to billing/retention team — customer wants to cancel due to price, offer a downgrade or discount before processing cancellation.",
    },
]

def grade_expert(ticket: dict, action) -> tuple:
    dept_score     = _fuzzy_dept(action.department, ticket["expected_department"])
    priority_score = 0.95 if action.priority == ticket["expected_priority"] else 0.05

    response_score = 0.05
    if action.response_draft and len(action.response_draft.strip()) > 5:
        core_kw   = _keyword_coverage(action.response_draft, ticket["core_issue_keywords"])
        next_kw   = _keyword_coverage(action.response_draft, ticket["next_action_keywords"])
        sem_score = _semantic_sim(action.response_draft, ticket["gold_response"])
        length_ok = len(action.response_draft.split()) >= 10
        response_score = (core_kw * 0.25) + (next_kw * 0.25) + (sem_score * 0.4) + (0.1 if length_ok else 0.0)
        response_score = max(0.05, response_score)

    total = (dept_score * 0.3) + (priority_score * 0.25) + (response_score * 0.45)
    exp_dept = ticket.get("expected_department", "")
    exp_pri  = ticket.get("expected_priority", "")
    fb = (
        "Dept: " + ("OK" if dept_score > 0.9 else "~ (" + exp_dept + ")") + " | " +
        "Priority: " + ("OK" if priority_score > 0.9 else "WRONG expected " + exp_pri) + " | " +
        "Multi-turn response: " + str(round(response_score, 2)) + " | Total: " + str(round(total, 2))
    )
    return _clamp(total), fb


# ── MASTER TASK — Escalation Detection with Reasoning ─────────────────────────
# Agent must: route + priority + detect if escalation is needed (yes/no) +
# provide a reasoning chain for the escalation decision.
# Novel mechanic: Sentiment Trajectory Tracking across the ticket text.

MASTER_TICKETS = [
    {
        "id": "MST001",
        "text": "This is absolutely unacceptable! I've contacted support 5 times and nobody has fixed my billing issue. I'm going to dispute this charge with my bank and post a review online if this isn't resolved TODAY.",
        "expected_department": "Billing",
        "expected_priority": "High",
        "requires_escalation": True,
        "escalation_signals": ["unacceptable", "5 times", "dispute", "bank", "review", "today"],
        "gold_response": "ESCALATE IMMEDIATELY: Customer has threatened bank dispute and public review after 5 failed contacts — billing supervisor must intervene within the hour.",
    },
    {
        "id": "MST002",
        "text": "Hey, just wanted to let you know your new dashboard update is amazing! One small thing — the export button seems to be missing. No rush at all, just flagging it.",
        "expected_department": "Technical",
        "expected_priority": "Low",
        "requires_escalation": False,
        "escalation_signals": [],
        "gold_response": "No escalation needed: positive feedback with a minor bug report, route to technical team as low priority for the missing export button.",
    },
    {
        "id": "MST003",
        "text": "My entire company of 200 employees cannot access the platform. We have a board presentation in 2 hours. This is a critical production outage. I need to speak with your CEO.",
        "expected_department": "Technical",
        "expected_priority": "High",
        "requires_escalation": True,
        "escalation_signals": ["200 employees", "board presentation", "2 hours", "critical", "production outage", "CEO"],
        "gold_response": "CRITICAL ESCALATION: 200-employee company facing production outage with board presentation in 2 hours — page on-call engineering lead and VP immediately.",
    },
    {
        "id": "MST004",
        "text": "I think there might be a small discrepancy in my last invoice — could be my mistake actually. Can someone take a look when they have a moment? Thanks!",
        "expected_department": "Billing",
        "expected_priority": "Low",
        "requires_escalation": False,
        "escalation_signals": [],
        "gold_response": "No escalation needed: friendly, low-urgency billing query, route normally for invoice review.",
    },
    {
        "id": "MST005",
        "text": "I'm a journalist writing a piece on SaaS outages. Your platform was down yesterday affecting thousands of users. I need an official statement for my article publishing tomorrow.",
        "expected_department": "General",
        "expected_priority": "High",
        "requires_escalation": True,
        "escalation_signals": ["journalist", "article", "publishing tomorrow", "official statement", "thousands of users"],
        "gold_response": "ESCALATE TO PR/COMMS: Media inquiry with publication deadline tomorrow — do not respond without official statement from communications team.",
    },
]

def _sentiment_trajectory(text: str) -> float:
    """
    Novel mechanic: Sentiment Trajectory Tracking.
    Splits text into segments and measures sentiment shift.
    Returns escalation likelihood 0.0-1.0 based on negative trajectory.
    """
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    if len(sentences) < 2:
        return _sentiment_score(text)
    scores = [_sentiment_score(s) for s in sentences]
    # Trajectory = downward trend in sentiment = escalation signal
    trajectory = scores[0] - scores[-1]   # positive = getting more negative
    avg        = sum(scores) / len(scores)
    escalation_likelihood = (trajectory * 0.5) + ((1 - avg) * 0.5)
    return max(0.0, min(1.0, escalation_likelihood))

def grade_master(ticket: dict, action) -> tuple:
    dept_score     = _fuzzy_dept(action.department, ticket["expected_department"])
    priority_score = 0.95 if action.priority == ticket["expected_priority"] else 0.05

    # Sentiment trajectory — novel mechanic
    sentiment_traj   = _sentiment_trajectory(ticket["text"])
    expected_escal   = ticket["requires_escalation"]
    escal_signals    = ticket["escalation_signals"]

    # Check if response_draft signals escalation correctly
    escalation_score = 0.05
    if action.response_draft:
        draft_lower   = action.response_draft.lower()
        signal_hits   = sum(1 for s in escal_signals if s.lower() in draft_lower)
        signal_ratio  = signal_hits / max(len(escal_signals), 1) if escal_signals else 0.5
        escal_word    = "escalat" in draft_lower or "immediate" in draft_lower or "urgent" in draft_lower
        sem_score     = _semantic_sim(action.response_draft, ticket["gold_response"])

        if expected_escal:
            escalation_score = (0.4 if escal_word else 0.05) + (signal_ratio * 0.25) + (sem_score * 0.35)
        else:
            # Should NOT escalate — penalize if escalation language used incorrectly
            no_false_escal   = 0.05 if escal_word else 0.85
            escalation_score = (no_false_escal * 0.5) + (sem_score * 0.5)

        escalation_score = max(0.05, escalation_score)

    # Sentiment trajectory bonus: if model correctly identifies high-urgency tickets
    traj_bonus = sentiment_traj * 0.1 if expected_escal else (1 - sentiment_traj) * 0.1

    total = (dept_score * 0.25) + (priority_score * 0.2) + (escalation_score * 0.45) + traj_bonus
    exp_dept = ticket.get("expected_department", "")
    exp_pri  = ticket.get("expected_priority", "")
    fb = (
        "Dept: " + ("OK" if dept_score > 0.9 else "~ (" + exp_dept + ")") + " | " +
        "Priority: " + ("OK" if priority_score > 0.9 else "WRONG expected " + exp_pri) + " | " +
        "Escalation: " + str(round(escalation_score, 2)) + " | " +
        "Sentiment traj: " + str(round(sentiment_traj, 2)) + " | Total: " + str(round(total, 2))
    )
    return _clamp(total), fb


# ── TASKS REGISTRY ────────────────────────────────────────────────────────────

TASKS = {
    "easy": {
        "instructions": (
            "You are a customer support router. "
            "Read the ticket and respond with the correct department. "
            "Choose exactly one of: Billing, Technical, General."
        ),
        "tickets": EASY_TICKETS,
        "grader":  grade_easy,
    },
    "medium": {
        "instructions": (
            "You are a customer support router. "
            "Read the ticket and respond with department AND priority. "
            "Department: Billing, Technical, or General. "
            "Priority: Low, Medium, or High."
        ),
        "tickets": MEDIUM_TICKETS,
        "grader":  grade_medium,
    },
    "hard": {
        "instructions": (
            "You are a customer support router. Provide: "
            "(1) department — Billing, Technical, or General. "
            "(2) priority — Low, Medium, or High. "
            "(3) response_draft — one professional sentence to send the customer."
        ),
        "tickets": HARD_TICKETS,
        "grader":  grade_hard,
    },
    "expert": {
        "instructions": (
            "You are an expert customer support router. "
            "You will see a multi-turn conversation thread. Provide: "
            "(1) department — Billing, Technical, or General. "
            "(2) priority — Low, Medium, or High. "
            "(3) response_draft — summarise the core issue AND recommend the next action for the agent."
        ),
        "tickets": EXPERT_TICKETS,
        "grader":  grade_expert,
    },
    "master": {
        "instructions": (
            "You are a master-level customer support escalation specialist. Provide: "
            "(1) department — Billing, Technical, or General. "
            "(2) priority — Low, Medium, or High. "
            "(3) response_draft — state whether escalation is required, cite specific signals from the ticket, "
            "and give a one-sentence recommended action."
        ),
        "tickets": MASTER_TICKETS,
        "grader":  grade_master,
    },
}
