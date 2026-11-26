# ---------- config (module-level globals) ----------
MAX_POINT_CHARS = 200

def clean(val):
    val = val.strip(" *\"'")
    return "" if val.lower() in ("", "none", "n/a") else val[:MAX_POINT_CHARS]


def update_debate_state(state):
    # Call once per turn, on the accepted reply only.
    u = state["pending_update"]
    if u.get("OPPONENT_POINT"):
        state["user_arguments"].append(u["OPPONENT_POINT"])
    if u.get("MY_POINT"):
        state["ai_arguments"].append(u["MY_POINT"])
    if "UNANSWERED" in u:
        state["unanswered"] = u["UNANSWERED"]

    # Evidence comes from verified citations, not from the model's say-so.
    seen = {e["url"] for e in state["evidence_used"]}
    for c in state["citations"]:
        if c.get("verified") and c["url"] not in seen:
            state["evidence_used"].append({"url": c["url"], "quote": c["quote"]})
            seen.add(c["url"])
    return state


def bullets(items):
    return "\n".join("- " + i for i in items)


def build_state_section(state):
    # Returned by the recall_state tool. Empty string when nothing is tracked yet.
    blocks = []
    if state["ai_arguments"]:
        blocks.append("Points you have already made (do not repeat them):\n"
                      + bullets(state["ai_arguments"]))
    if state["user_arguments"]:
        blocks.append("Points the opponent has made so far:\n"
                      + bullets(state["user_arguments"]))
    if state["unanswered"]:
        blocks.append("Opponent points you still owe an answer to:\n"
                      + bullets(state["unanswered"]))
    if state["evidence_used"]:
        blocks.append("Sources you have already cited (prefer fresh sources for new points):\n"
                      + bullets([e["url"] for e in state["evidence_used"]]))
    if not blocks:
        return ""
    return "DEBATE STATE (tracked from earlier turns)\n" + "\n\n".join(blocks) + "\n"