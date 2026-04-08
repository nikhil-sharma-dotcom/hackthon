"""
Task definitions and graders for CustomerSupportEnv.

THE TWIST — Sentiment-Aware Escalation:
  Every ticket carries a hidden `anger_level` (1-5) and a `repeat_customer` flag.
  The correct priority is NOT just about issue severity — it also depends on
  how angry the customer is and whether they've complained before.

  A billing question from a furious repeat customer = High priority.
  A crashed app from a polite first-timer          = Medium priority.

  This forces the agent to read tone, not just topic — something keyword-based
  systems fail at and makes the environment genuinely non-trivial.

  Graders return (score: float 0.0-1.0, feedback: str)
"""

# ── EASY TASK ─────────────────────────────────────────────────────────────────
# Agent must route ticket to correct department only.
# Tickets are deliberately clear-cut here.

EASY_TICKETS = [
    {
        "id": "E001",
        "text": "Hi, I was charged twice for my subscription this month. Please help!",
        "expected_department": "Billing",
        "anger_level": 2,
        "repeat_customer": False,
    },
    {
        "id": "E002",
        "text": "I cannot log into my account. The app keeps crashing on startup.",
        "expected_department": "Technical",
        "anger_level": 2,
        "repeat_customer": False,
    },
    {
        "id": "E003",
        "text": "What are your business hours and where are your offices located?",
        "expected_department": "General",
        "anger_level": 1,
        "repeat_customer": False,
    },
    {
        "id": "E004",
        "text": "My invoice shows a wrong amount. I need a refund immediately.",
        "expected_department": "Billing",
        "anger_level": 3,
        "repeat_customer": False,
    },
    {
        "id": "E005",
        "text": "The API integration keeps returning 500 errors on our end.",
        "expected_department": "Technical",
        "anger_level": 2,
        "repeat_customer": False,
    },
    {
        "id": "E006",
        "text": "Can I get a copy of my last three invoices for tax purposes?",
        "expected_department": "Billing",
        "anger_level": 1,
        "repeat_customer": False,
    },
    {
        "id": "E007",
        "text": "Your mobile app is completely broken on iOS 17. Nothing works.",
        "expected_department": "Technical",
        "anger_level": 3,
        "repeat_customer": False,
    },
    {
        "id": "E008",
        "text": "Do you offer annual pricing plans or only monthly subscriptions?",
        "expected_department": "General",
        "anger_level": 1,
        "repeat_customer": False,
    },
]


def grade_easy(ticket: dict, action) -> tuple:
    correct = ticket["expected_department"]
    if action.department == correct:
        return 1.0, f"Correct! Routed to {correct}."
    return 0.0, f"Wrong. Expected '{correct}', got '{action.department}'."


# ── MEDIUM TASK ───────────────────────────────────────────────────────────────
# THE TWIST KICKS IN HERE.
# Agent must route + assign priority.
# Priority is determined by: issue severity × anger_level × repeat_customer.
#
# Escalation rules baked into expected_priority:
#   - repeat_customer AND anger_level >= 3 → always bump one level up
#   - anger_level == 5 → always High regardless of issue severity
#   - Polite first-timer with minor issue → Low
#
# Agents that only look at issue keywords will fail on ambiguous tickets.

MEDIUM_TICKETS = [
    {
        "id": "M001",
        "text": "URGENT: Our entire payment system is down. No transactions are going through!",
        "expected_department": "Billing",
        "expected_priority": "High",
        "anger_level": 5,
        "repeat_customer": True,
        "hint": "Explicit urgency + repeat angry customer = High",
    },
    {
        "id": "M002",
        "text": "Just wondering if you have a student discount available.",
        "expected_department": "General",
        "expected_priority": "Low",
        "anger_level": 1,
        "repeat_customer": False,
        "hint": "Polite inquiry, first-timer = Low",
    },
    {
        "id": "M003",
        # Tricky: slow dashboard sounds Medium but this customer has complained 3 times
        # and is visibly frustrated — escalate to High
        "text": "This is the THIRD time I'm writing about your sluggish dashboard. "
                "It has been 'loading slowly' for two months and nothing gets fixed!",
        "expected_department": "Technical",
        "expected_priority": "High",
        "anger_level": 4,
        "repeat_customer": True,
        "hint": "Slow dashboard normally = Medium, but repeat + anger_level=4 → High",
    },
    {
        "id": "M004",
        "text": "I was billed for a plan I cancelled 3 months ago. This keeps happening!",
        "expected_department": "Billing",
        "expected_priority": "High",
        "anger_level": 4,
        "repeat_customer": True,
        "hint": "Repeat billing error + angry repeat customer = High",
    },
    {
        "id": "M005",
        "text": "Could you update my email address in your records when you get a chance?",
        "expected_department": "General",
        "expected_priority": "Low",
        "anger_level": 1,
        "repeat_customer": False,
        "hint": "Routine admin request, polite first-timer = Low",
    },
    {
        "id": "M006",
        # Deceptive: sounds technical and urgent but the customer is calm and new
        "text": "Hi, I'm getting a 404 error on one specific page. Not blocking me, "
                "just wanted to report it. No rush at all!",
        "expected_department": "Technical",
        "expected_priority": "Low",
        "anger_level": 1,
        "repeat_customer": False,
        "hint": "Bug report but customer says no rush, polite, first-timer = Low",
    },
    {
        "id": "M007",
        # Looks like Low priority (discount question) but it's a repeat customer who
        # was previously ignored — Medium
        "text": "I asked about enterprise pricing two weeks ago and never got a reply. "
                "Following up again.",
        "expected_department": "General",
        "expected_priority": "Medium",
        "anger_level": 3,
        "repeat_customer": True,
        "hint": "Follow-up ignored query from repeat customer = Medium (bump from Low)",
    },
    {
        "id": "M008",
        "text": "I am absolutely furious. I have lost ALL my project data and your team "
                "has not responded in 48 hours. This is a disaster for my business.",
        "expected_department": "Technical",
        "expected_priority": "High",
        "anger_level": 5,
        "repeat_customer": True,
        "hint": "Data loss + anger=5 + repeat customer = High",
    },
]


def grade_medium(ticket: dict, action) -> tuple:
    correct_dept     = ticket["expected_department"]
    correct_priority = ticket["expected_priority"]

    dept_ok     = action.department == correct_dept
    priority_ok = action.priority   == correct_priority

    hint = ticket.get("hint", "")

    if dept_ok and priority_ok:
        return 1.0, f"Perfect! Department={correct_dept}, Priority={correct_priority}."
    elif dept_ok and not priority_ok:
        return 0.5, (
            f"Department correct ({correct_dept}), but priority wrong. "
            f"Expected '{correct_priority}', got '{action.priority}'. "
            f"Hint: {hint}"
        )
    elif not dept_ok and priority_ok:
        return 0.3, (
            f"Priority correct ({correct_priority}), but department wrong. "
            f"Expected '{correct_dept}', got '{action.department}'. "
            f"Hint: {hint}"
        )
    else:
        return 0.0, (
            f"Both wrong. Expected dept='{correct_dept}', priority='{correct_priority}'. "
            f"Hint: {hint}"
        )


# ── HARD TASK ─────────────────────────────────────────────────────────────────
# Agent must route + priority + write a tone-matched response draft.
#
# THE HARD TWIST: response tone must match customer's anger level.
#   - anger_level 1-2 → friendly/neutral tone required → key: ["happy to", "feel free", "let us know"]
#   - anger_level 3   → empathetic tone → key: ["understand", "apolog", "look into"]
#   - anger_level 4-5 → urgent/owning tone → key: ["escalat", "priorit", "urgent", "personally"]
#
# Grader checks BOTH content keywords AND tone-match keywords.
# A generic "Thank you for contacting us" scores near 0 for high-anger tickets.

HARD_TICKETS = [
    {
        "id": "H001",
        "text": "I've been waiting 2 weeks for my refund. Nobody has responded to my emails. "
                "I am losing patience and will dispute this charge with my bank.",
        "expected_department": "Billing",
        "expected_priority": "High",
        "anger_level": 5,
        "repeat_customer": True,
        "content_keywords": ["refund", "escalat", "resolve", "urgent", "priorit"],
        "tone_keywords": ["personally", "escalat", "urgent", "sincerely apologize", "immediately"],
        "tone_required": "urgent",
    },
    {
        "id": "H002",
        "text": "Your mobile app crashes every time I try to upload a file. I have a live demo tomorrow!",
        "expected_department": "Technical",
        "expected_priority": "High",
        "anger_level": 4,
        "repeat_customer": False,
        "content_keywords": ["crash", "upload", "engineer", "fix", "priorit"],
        "tone_keywords": ["escalat", "priorit", "engineer", "urgent", "apolog"],
        "tone_required": "urgent",
    },
    {
        "id": "H003",
        "text": "I'd like to know more about upgrading to the enterprise plan when you get a chance.",
        "expected_department": "General",
        "expected_priority": "Low",
        "anger_level": 1,
        "repeat_customer": False,
        "content_keywords": ["enterprise", "upgrade", "plan", "team"],
        "tone_keywords": ["happy to", "feel free", "would love", "reach out", "let us know"],
        "tone_required": "friendly",
    },
    {
        "id": "H004",
        # Tricky: workspace access sounds Technical+High but customer is calm and new
        # — still Technical+Medium, and response should be empathetic not panicked
        "text": "Hi there, just noticed our shared workspace seems to be having access issues today. "
                "Not sure if it's on our end or yours. Thanks.",
        "expected_department": "Technical",
        "expected_priority": "Medium",
        "anger_level": 2,
        "repeat_customer": False,
        "content_keywords": ["access", "workspace", "investigate", "look into", "team"],
        "tone_keywords": ["understand", "look into", "happy to", "investigate", "let you know"],
        "tone_required": "empathetic",
    },
    {
        "id": "H005",
        "text": "I accidentally deleted some project files. Is there any way to recover them? No rush.",
        "expected_department": "Technical",
        "expected_priority": "Medium",
        "anger_level": 1,
        "repeat_customer": False,
        "content_keywords": ["recover", "data", "backup", "files", "restore"],
        "tone_keywords": ["happy to", "assist", "look into", "check", "feel free"],
        "tone_required": "friendly",
    },
    {
        "id": "H006",
        "text": "This is completely unacceptable. You charged me AGAIN after I cancelled. "
                "Third time this year. I want a full refund and a written explanation NOW.",
        "expected_department": "Billing",
        "expected_priority": "High",
        "anger_level": 5,
        "repeat_customer": True,
        "content_keywords": ["refund", "escalat", "error", "billing", "cancel"],
        "tone_keywords": ["sincerely apologize", "personally", "immediately", "escalat", "urgent"],
        "tone_required": "urgent",
    },
    {
        "id": "H007",
        "text": "I got an error message when trying to export my report. It said 'server timeout'. "
                "Happened once, worked on retry. Just flagging it.",
        "expected_department": "Technical",
        "expected_priority": "Low",
        "anger_level": 1,
        "repeat_customer": False,
        "content_keywords": ["timeout", "export", "error", "report", "flag"],
        "tone_keywords": ["thank", "noted", "team", "monitor", "let us know"],
        "tone_required": "friendly",
    },
    {
        "id": "H008",
        "text": "I've been trying to reach someone for 3 days about a double charge. "
                "I'm getting really frustrated with the lack of response.",
        "expected_department": "Billing",
        "expected_priority": "High",
        "anger_level": 4,
        "repeat_customer": True,
        "content_keywords": ["charge", "refund", "response", "escalat", "apologize"],
        "tone_keywords": ["apologize", "escalat", "immediately", "priorit", "understand your frustration"],
        "tone_required": "urgent",
    },
]


def grade_hard(ticket: dict, action) -> tuple:
    correct_dept     = ticket["expected_department"]
    correct_priority = ticket["expected_priority"]
    content_kws      = ticket["content_keywords"]
    tone_kws         = ticket["tone_keywords"]
    tone_required    = ticket["tone_required"]
    anger            = ticket["anger_level"]

    dept_ok     = action.department == correct_dept
    priority_ok = action.priority   == correct_priority

    dept_score     = 1.0 if dept_ok     else 0.0
    priority_score = 1.0 if priority_ok else 0.0

    # ── Response scoring (the clever part) ──────────────────────────────────
    response_score = 0.0
    tone_feedback  = ""

    if action.response_draft:
        draft_lower = action.response_draft.lower()

        # Content keyword coverage (40% of response score)
        content_hits  = sum(1 for kw in content_kws if kw.lower() in draft_lower)
        content_score = min(content_hits / max(len(content_kws), 1), 1.0)

        # Tone keyword match (40% of response score)
        tone_hits  = sum(1 for kw in tone_kws if kw.lower() in draft_lower)
        tone_score = min(tone_hits / max(len(tone_kws), 1), 1.0)

        # Length check — minimum 8 words (10% of response score)
        length_score = 0.3 if len(action.response_draft.split()) >= 8 else 0.0

        # Tone mismatch penalty:
        # Using "happy to help!" for an anger=5 furious customer is wrong.
        # Using "urgent escalation" language for a calm first-timer is also wrong.
        tone_penalty = 0.0
        if tone_required == "urgent" and anger >= 4:
            # Check if they used generic/friendly phrases instead of urgent ones
            generic_phrases = ["happy to help", "feel free", "let us know", "thank you for reaching out"]
            used_generic = any(p in draft_lower for p in generic_phrases)
            if used_generic and tone_score < 0.2:
                tone_penalty = 0.3  # penalize dismissive tone for furious customer
                tone_feedback = " ⚠ Tone mismatch: used casual language for high-anger ticket."
        elif tone_required == "friendly" and anger <= 2:
            # Check if they used unnecessarily alarming language
            alarm_phrases = ["escalat", "urgent", "immediately", "crisis"]
            used_alarm = sum(1 for p in alarm_phrases if p in draft_lower) >= 2
            if used_alarm:
                tone_penalty = 0.2  # minor penalty for over-escalating a calm ticket
                tone_feedback = " ⚠ Tone mismatch: over-escalated language for a calm ticket."

        response_score = max(
            0.0,
            (content_score * 0.4) + (tone_score * 0.4) + length_score - tone_penalty
        )

    # Weighted total: dept=40%, priority=30%, response=30%
    total = round((dept_score * 0.4) + (priority_score * 0.3) + (response_score * 0.3), 2)

    feedback_parts = [
        f"Department: {'✓' if dept_ok else f'✗ (expected {correct_dept})'}",
        f"Priority: {'✓' if priority_ok else f'✗ (expected {correct_priority})'}",
        f"Response score: {round(response_score, 2)} [tone={tone_required}, anger={anger}/5]{tone_feedback}",
        f"Total: {total}",
    ]
    return total, " | ".join(feedback_parts)


# ── TASKS REGISTRY ────────────────────────────────────────────────────────────

TASKS = {
    "easy": {
        "instructions": (
            "You are a customer support router. "
            "Read the ticket and choose exactly one department: Billing, Technical, or General. "
            "Billing = payment/invoice/refund issues. "
            "Technical = bugs/errors/app issues. "
            "General = all other questions."
        ),
        "tickets": EASY_TICKETS,
        "grader":  grade_easy,
    },
    "medium": {
        "instructions": (
            "You are a customer support router. Read the ticket carefully — "
            "including the customer's tone and whether they mention this is a repeat issue. "
            "Provide: (1) department: Billing | Technical | General. "
            "(2) priority: Low | Medium | High. "
            "IMPORTANT: Priority depends on BOTH issue severity AND customer sentiment. "
            "A repeat customer who is visibly angry should be escalated even for minor issues. "
            "A polite first-time customer with a non-blocking bug = Low priority."
        ),
        "tickets": MEDIUM_TICKETS,
        "grader":  grade_medium,
    },
    "hard": {
        "instructions": (
            "You are a customer support router. Read the ticket carefully — "
            "the customer's anger level and history matter as much as the issue type. "
            "Provide: (1) department: Billing | Technical | General. "
            "(2) priority: Low | Medium | High. "
            "(3) response_draft: A single professional sentence to send the customer. "
            "CRITICAL: Your response tone must match the customer's emotional state. "
            "For furious or repeat customers: use urgent, owning language ('I am personally escalating this immediately'). "
            "For calm first-timers: use friendly, helpful language ('Happy to help, let me look into this!'). "
            "Generic responses like 'Thank you for contacting us' score near zero."
        ),
        "tickets": HARD_TICKETS,
        "grader":  grade_hard,
    },
}
