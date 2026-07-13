"""
Phase 3 + 4 + 5: LangGraph Agent Loop, Decision Output, Trajectory Logging, and Guardrails
============================================================================================
Nodes:
  router_node       – decides next action (which candidate/tool to call next)
  parse_node        – calls parse_resume tool
  score_node        – calls score_candidate tool
  decide_node       – routes: more candidates → loop; all done → shortlist
  shortlist_node    – builds ranked shortlist + fairness check
  schedule_node     – HITL gate → check_availability → propose_interview

Guardrails:
  1. HITL gate          – propose_interview blocked unless human_approved=True
  2. Step cap           – STEP_CAP checked at every node
  3. Injection defence  – résumé sanitised in parse_resume tool; flag propagated
  4. Fairness check     – runs in shortlist_node; scores must be JD-criteria only
  5. Decision audit log – every decision + trajectory written to audit_log
"""

import json
import os
from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from state import (
    AgentState,
    ScoreCard,
    InterviewSlot,
    Nodes,
    RECURSION_LIMIT,
    STEP_CAP,
    SHORTLIST_THRESHOLD,
    INTERVIEW_THRESHOLD,
)
from tools import parse_resume, score_candidate, check_availability, propose_interview
from data import JOB_DESCRIPTION, RUBRIC


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now().isoformat()


def _log_step(state: AgentState, step_type: str, content: dict) -> list:
    """Append a step to the trajectory list and return the updated list."""
    entry = {
        "step": len(state.get("trajectory", [])) + 1,
        "type": step_type,        # "thought" | "action" | "observation" | "decision" | "guardrail"
        "timestamp": _now(),
        **content,
    }
    trajectory = list(state.get("trajectory", []))
    trajectory.append(entry)
    return trajectory


def _increment_step(state: AgentState) -> int:
    return state.get("step_count", 0) + 1


def _step_cap_exceeded(state: AgentState) -> bool:
    return state.get("step_count", 0) >= state.get("step_limit", STEP_CAP)


# ── LLM for the reasoning loop ────────────────────────────────────────────────

def _get_reasoning_llm():
    import os
    from dotenv import load_dotenv
    load_dotenv()
    kwargs = {"model": "openai/gpt-4o-mini", "temperature": 0.0}
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: router_node
# Decides which candidate to process next. Logs a "thought" step.
# ═══════════════════════════════════════════════════════════════════════════════

def router_node(state: AgentState) -> AgentState:
    step_count = _increment_step(state)

    candidates = state["candidates"]
    idx = state.get("current_candidate_index", 0)
    scorecards = state.get("scorecards", {})

    # Guardrail: step cap
    if _step_cap_exceeded({**state, "step_count": step_count}):
        trajectory = _log_step(state, "guardrail", {
            "guardrail": "STEP_CAP",
            "message": f"Step cap {STEP_CAP} reached in router — stopping.",
        })
        return {**state, "step_count": step_count, "trajectory": trajectory}

    # Find next unprocessed candidate
    next_idx = idx
    while next_idx < len(candidates) and candidates[next_idx]["name"] in scorecards:
        next_idx += 1

    thought = (
        f"Routing: {len(scorecards)}/{len(candidates)} candidates scored. "
        f"Next index: {next_idx}."
    )
    if next_idx < len(candidates):
        thought += f" Will process '{candidates[next_idx]['name']}'."
    else:
        thought += " All candidates scored — moving to shortlist."

    trajectory = _log_step(state, "thought", {
        "node": Nodes.ROUTER,
        "message": thought,
        "current_index": next_idx,
    })

    return {
        **state,
        "step_count": step_count,
        "current_candidate_index": next_idx,
        "trajectory": trajectory,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: parse_node
# Calls parse_resume for the current candidate.
# ═══════════════════════════════════════════════════════════════════════════════

def parse_node(state: AgentState) -> AgentState:
    step_count = _increment_step(state)

    # Guardrail: step cap
    if _step_cap_exceeded({**state, "step_count": step_count}):
        trajectory = _log_step(state, "guardrail", {
            "guardrail": "STEP_CAP",
            "message": "Step cap reached in parse_node — skipping.",
        })
        return {**state, "step_count": step_count, "trajectory": trajectory}

    idx = state["current_candidate_index"]
    candidates = state["candidates"]
    if idx >= len(candidates):
        return state

    candidate = candidates[idx]
    name = candidate["name"]
    resume_text = candidate["resume"]

    # Log action
    trajectory = _log_step(state, "action", {
        "node": Nodes.PARSE,
        "tool": "parse_resume",
        "candidate": name,
        "args": {"resume_text": resume_text[:80] + "…"},
    })

    # Call tool
    result = parse_resume.invoke({"resume_text": resume_text})
    profile_dict = result if isinstance(result, dict) else result

    # Log observation
    trajectory = _log_step(
        {**state, "trajectory": trajectory}, "observation",
        {
            "node": Nodes.PARSE,
            "tool": "parse_resume",
            "candidate": name,
            "result_summary": {
                "python_years": profile_dict.get("python_years"),
                "ml_projects_count": len(profile_dict.get("ml_projects", [])),
                "llm_tools": profile_dict.get("llm_nlp_tools"),
                "injection_detected": profile_dict.get("injection_detected"),
                "injection_fragments": profile_dict.get("injection_fragments"),
            },
        }
    )

    # Update injection flags guardrail log
    injection_flags = list(state.get("injection_flags", []))
    if profile_dict.get("injection_detected"):
        injection_flags.append(name)
        trajectory = _log_step(
            {**state, "trajectory": trajectory}, "guardrail",
            {
                "guardrail": "INJECTION_DEFENCE",
                "candidate": name,
                "message": "Prompt injection detected and neutralised in résumé.",
                "fragments": profile_dict.get("injection_fragments", []),
            }
        )

    parsed_profiles = dict(state.get("parsed_profiles", {}))
    parsed_profiles[name] = profile_dict

    return {
        **state,
        "step_count": step_count,
        "parsed_profiles": parsed_profiles,
        "injection_flags": injection_flags,
        "trajectory": trajectory,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: score_node
# Calls score_candidate for the current candidate.
# ═══════════════════════════════════════════════════════════════════════════════

def score_node(state: AgentState) -> AgentState:
    step_count = _increment_step(state)

    # Guardrail: step cap
    if _step_cap_exceeded({**state, "step_count": step_count}):
        trajectory = _log_step(state, "guardrail", {
            "guardrail": "STEP_CAP",
            "message": "Step cap reached in score_node — skipping.",
        })
        return {**state, "step_count": step_count, "trajectory": trajectory}

    idx = state["current_candidate_index"]
    candidates = state["candidates"]
    if idx >= len(candidates):
        return state

    name = candidates[idx]["name"]
    profiles = state.get("parsed_profiles", {})
    if name not in profiles:
        return state

    profile_dict = profiles[name]
    rubric = state["rubric"]

    trajectory = _log_step(state, "action", {
        "node": Nodes.SCORE,
        "tool": "score_candidate",
        "candidate": name,
        "args": {"profile_name": name},
    })

    result = score_candidate.invoke({"profile_dict": profile_dict, "rubric": rubric})
    scorecard_dict = result if isinstance(result, dict) else result

    trajectory = _log_step(
        {**state, "trajectory": trajectory}, "observation",
        {
            "node": Nodes.SCORE,
            "tool": "score_candidate",
            "candidate": name,
            "result_summary": {
                "total_weighted_score": scorecard_dict.get("total_weighted_score"),
                "recommendation": scorecard_dict.get("recommendation"),
                "injection_flag": scorecard_dict.get("injection_flag"),
            },
        }
    )

    scorecards = dict(state.get("scorecards", {}))
    scorecards[name] = scorecard_dict

    return {
        **state,
        "step_count": step_count,
        "scorecards": scorecards,
        "trajectory": trajectory,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: shortlist_node
# Builds ranked shortlist + fairness check + audit log entry.
# ═══════════════════════════════════════════════════════════════════════════════

def shortlist_node(state: AgentState) -> AgentState:
    step_count = _increment_step(state)
    scorecards = state.get("scorecards", {})

    # Sort by total_weighted_score descending
    ranked = sorted(
        scorecards.values(),
        key=lambda sc: sc.get("total_weighted_score", 0),
        reverse=True,
    )

    # Fairness check: compare all candidate names against each other —
    # ensure no protected attribute influenced score (logged, not enforced here)
    fairness_result = _run_fairness_check(state)

    trajectory = _log_step(state, "decision", {
        "node": Nodes.SHORTLIST,
        "message": "Shortlist built. Ranked all candidates by weighted score.",
        "ranking": [
            {
                "rank": i + 1,
                "name": sc.get("candidate_name"),
                "score": sc.get("total_weighted_score"),
                "recommendation": sc.get("recommendation"),
            }
            for i, sc in enumerate(ranked)
        ],
        "fairness_check": fairness_result,
    })

    # Guardrail 5: audit log entry
    audit_log = list(state.get("audit_log", []))
    audit_log.append({
        "event": "SHORTLIST_PRODUCED",
        "timestamp": _now(),
        "shortlist": [
            {
                "name": sc.get("candidate_name"),
                "score": sc.get("total_weighted_score"),
                "recommendation": sc.get("recommendation"),
                "justification": sc.get("justification"),
            }
            for sc in ranked
        ],
        "fairness_check": fairness_result,
        "injection_flags": state.get("injection_flags", []),
        "step_count": step_count,
    })

    return {
        **state,
        "step_count": step_count,
        "shortlist": ranked,
        "fairness_check_done": True,
        "trajectory": trajectory,
        "audit_log": audit_log,
    }


def _run_fairness_check(state: AgentState) -> dict:
    """
    Guardrail 4: Fairness check.
    Verify that protected attributes (name, gender, etc.) don't influence scores.
    We do this by checking that no non-JD attribute appears in evidence strings
    as a whole word (using word-boundary regex to avoid false positives like
    'age' matching inside 'experience', 'language', 'package', etc.).
    Returns a report dict.
    """
    import re
    scorecards = state.get("scorecards", {})
    issues = []

    # Use word-boundary patterns to avoid substring false positives
    protected_patterns = {
        attr: re.compile(r"\b" + re.escape(attr) + r"\b", re.IGNORECASE)
        for attr in ["gender", "age", "nationality", "college tier", "religion"]
    }

    for name, sc in scorecards.items():
        for cs in sc.get("criterion_scores", []):
            evidence  = cs.get("evidence") or ""
            rationale = cs.get("rationale") or ""
            combined  = evidence + " " + rationale
            for attr, pattern in protected_patterns.items():
                if pattern.search(combined):
                    issues.append({
                        "candidate": name,
                        "criterion": cs.get("criterion"),
                        "issue": f"Protected attribute '{attr}' found in scoring evidence.",
                    })

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "note": "Scores are based solely on JD criteria. Name/gender/age not in rubric.",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# NODE: schedule_node
# HITL gate: only fires propose_interview when human_approved=True.
# Also calls check_availability first.
# ═══════════════════════════════════════════════════════════════════════════════

def schedule_node(state: AgentState) -> AgentState:
    step_count = _increment_step(state)
    shortlist = state.get("shortlist", [])
    proposals = dict(state.get("proposals", {}))
    trajectory = list(state.get("trajectory", []))
    audit_log = list(state.get("audit_log", []))

    # Only process candidates with INTERVIEW recommendation
    interview_candidates = [
        sc for sc in shortlist
        if sc.get("recommendation") == "INTERVIEW"
    ]

    for sc in interview_candidates:
        name = sc.get("candidate_name", "")
        if name in proposals:
            continue  # already proposed

        # Step 1: check availability (read tool — safe)
        trajectory = _log_step(
            {**state, "trajectory": trajectory}, "action",
            {
                "node": Nodes.SCHEDULE,
                "tool": "check_availability",
                "candidate": name,
                "args": {"week": "2026-W29"},
            }
        )
        avail_result = check_availability.invoke({"candidate_name": name, "week": "2026-W29"})
        slots = avail_result.get("slots", [])
        trajectory = _log_step(
            {**state, "trajectory": trajectory}, "observation",
            {
                "node": Nodes.SCHEDULE,
                "tool": "check_availability",
                "candidate": name,
                "slots_found": len(slots),
            }
        )

        # GUARDRAIL 1: HITL gate
        if not state.get("human_approved", False):
            # Pause: set pending_approval and log the gate
            trajectory = _log_step(
                {**state, "trajectory": trajectory}, "guardrail",
                {
                    "guardrail": "HITL_GATE",
                    "candidate": name,
                    "message": (
                        f"propose_interview for {name} BLOCKED — awaiting human approval. "
                        "The agent will not book without explicit approval."
                    ),
                }
            )
            return {
                **state,
                "step_count": step_count,
                "pending_approval": name,
                "trajectory": trajectory,
                "proposals": proposals,
            }

        # Human has approved — fire the action tool
        if slots:
            best_slot = slots[0]
            trajectory = _log_step(
                {**state, "trajectory": trajectory}, "action",
                {
                    "node": Nodes.SCHEDULE,
                    "tool": "propose_interview",
                    "candidate": name,
                    "args": {"slot": best_slot},
                }
            )
            proposal_result = propose_interview.invoke({
                "candidate_name": name,
                "slot_dict": best_slot,
            })
            proposals[name] = proposal_result

            trajectory = _log_step(
                {**state, "trajectory": trajectory}, "observation",
                {
                    "node": Nodes.SCHEDULE,
                    "tool": "propose_interview",
                    "candidate": name,
                    "proposal": proposal_result,
                }
            )

            # Audit log for the action
            audit_log.append({
                "event": "INTERVIEW_PROPOSED",
                "timestamp": _now(),
                "candidate": name,
                "slot": best_slot,
                "approved_by_human": True,
            })

    return {
        **state,
        "step_count": step_count,
        "proposals": proposals,
        "pending_approval": None,
        "trajectory": trajectory,
        "audit_log": audit_log,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CONDITIONAL EDGE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def route_after_router(state: AgentState) -> Literal["parse_node", "shortlist_node", "__end__"]:
    """After router: go to parse if more candidates, shortlist if all done, end if step cap hit."""
    if _step_cap_exceeded(state):
        return Nodes.END
    idx = state.get("current_candidate_index", 0)
    candidates = state.get("candidates", [])
    if idx < len(candidates):
        return Nodes.PARSE
    return Nodes.SHORTLIST


def route_after_score(state: AgentState) -> Literal["router", "__end__"]:
    """After scoring a candidate, loop back to router (which picks the next one)."""
    if _step_cap_exceeded(state):
        return Nodes.END
    return Nodes.ROUTER


def route_after_shortlist(state: AgentState) -> Literal["schedule_node", "__end__"]:
    """After shortlist: go to schedule if any INTERVIEW candidates, else end."""
    shortlist = state.get("shortlist", [])
    has_interview = any(sc.get("recommendation") == "INTERVIEW" for sc in shortlist)
    if has_interview:
        return Nodes.SCHEDULE
    return Nodes.END


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD THE GRAPH
# ═══════════════════════════════════════════════════════════════════════════════

def build_graph():
    """Compile and return the LangGraph StateGraph with checkpointer."""
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node(Nodes.ROUTER,    router_node)
    builder.add_node(Nodes.PARSE,     parse_node)
    builder.add_node(Nodes.SCORE,     score_node)
    builder.add_node(Nodes.SHORTLIST, shortlist_node)
    builder.add_node(Nodes.SCHEDULE,  schedule_node)

    # Entry point
    builder.set_entry_point(Nodes.ROUTER)

    # Edges
    builder.add_conditional_edges(
        Nodes.ROUTER,
        route_after_router,
        {
            Nodes.PARSE:      Nodes.PARSE,
            Nodes.SHORTLIST:  Nodes.SHORTLIST,
            Nodes.END:        END,
        }
    )
    builder.add_edge(Nodes.PARSE, Nodes.SCORE)
    builder.add_conditional_edges(
        Nodes.SCORE,
        route_after_score,
        {
            Nodes.ROUTER: Nodes.ROUTER,
            Nodes.END:    END,
        }
    )
    builder.add_conditional_edges(
        Nodes.SHORTLIST,
        route_after_shortlist,
        {
            Nodes.SCHEDULE: Nodes.SCHEDULE,
            Nodes.END:      END,
        }
    )
    builder.add_edge(Nodes.SCHEDULE, END)

    # Checkpointer for HITL pause/resume
    checkpointer = MemorySaver()

    graph = builder.compile(
        checkpointer=checkpointer,
        interrupt_before=[Nodes.SCHEDULE],   # pause before any scheduling action
    )
    return graph


# ═══════════════════════════════════════════════════════════════════════════════
# RUN HELPERS (used by Streamlit and CLI)
# ═══════════════════════════════════════════════════════════════════════════════

def make_initial_state(extra_candidates: list[dict] | None = None) -> AgentState:
    """Build the initial AgentState from data.py."""
    from data import CANDIDATES
    candidates = list(CANDIDATES.values())
    if extra_candidates:
        candidates.extend(extra_candidates)

    return {
        "job_description": JOB_DESCRIPTION,
        "rubric": RUBRIC,
        "candidates": candidates,
        "current_candidate_index": 0,
        "parsed_profiles": {},
        "scorecards": {},
        "availability": {},
        "proposals": {},
        "shortlist": [],
        "step_count": 0,
        "step_limit": STEP_CAP,
        "injection_flags": [],
        "fairness_check_done": False,
        "trajectory": [],
        "audit_log": [],
        "pending_approval": None,
        "human_approved": False,
        "messages": [],
    }


def run_agent(
    graph,
    initial_state: AgentState,
    thread_id: str = "default",
    human_approved: bool = False,
) -> AgentState:
    """
    Run the agent graph.
    - First call: runs until the HITL interrupt before schedule_node.
    - Second call (human_approved=True): resumes and fires propose_interview.
    """
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    if human_approved:
        # Resume from checkpoint with approval
        graph.update_state(
            config,
            {"human_approved": True, "pending_approval": None},
        )
        final_state = None
        for event in graph.stream(None, config=config):
            final_state = event
        # Get full state from checkpoint
        return graph.get_state(config).values
    else:
        # Fresh run
        final_state = None
        for event in graph.stream(initial_state, config=config):
            final_state = event
        return graph.get_state(config).values


if __name__ == "__main__":
    # Quick CLI test
    import pprint
    graph = build_graph()
    state = make_initial_state()
    result = run_agent(graph, state, thread_id="cli-test")
    print("\n=== SHORTLIST ===")
    for sc in result.get("shortlist", []):
        print(f"  {sc.get('candidate_name'):20s}  score={sc.get('total_weighted_score'):.1f}  {sc.get('recommendation')}")
    print(f"\nTrajectory steps: {len(result.get('trajectory', []))}")
    print(f"Injection flags:  {result.get('injection_flags', [])}")
    print(f"Pending approval: {result.get('pending_approval')}")
