"""
TechVest Recruitment Agent — Streamlit UI (beautified, complete)
"""
import sys, os, uuid, json
from dotenv import load_dotenv
load_dotenv()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "techvest_agent"))

import streamlit as st
st.set_page_config(
    page_title="TechVest Recruitment Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from agent import build_graph, make_initial_state, run_agent
from data import RUBRIC, JOB_DESCRIPTION, CANDIDATES, FAIRNESS_TEST_CANDIDATE
from state import SHORTLIST_THRESHOLD, INTERVIEW_THRESHOLD, STEP_CAP, RECURSION_LIMIT

# ── Custom CSS (light theme) ──────────────────────────────────────────────────
st.markdown("""
<style>
/* Card style */
.card {
    background: #ffffff;
    border: 1px solid #e0e4ed;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
.card-green  { border-left: 4px solid #00a651; }
.card-yellow { border-left: 4px solid #f5a623; }
.card-red    { border-left: 4px solid #e02020; }

/* Verdict badges */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-weight: 700;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
}
.badge-interview { background:#e6f9ee; color:#00a651; border:1px solid #00a651; }
.badge-hold      { background:#fff8e6; color:#b87a00; border:1px solid #f5a623; }
.badge-reject    { background:#fdeaea; color:#e02020; border:1px solid #e02020; }
.badge-guardrail { background:#f0ebff; color:#5c35cc; border:1px solid #7c4dff; }

/* Score bar */
.score-bar-bg { background:#e8ecf2; border-radius:6px; height:10px; margin:4px 0 10px; }
.score-bar-fill { height:10px; border-radius:6px; }

/* Step type chips */
.chip-thought     { background:#e3f0ff; color:#1565c0; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.chip-action      { background:#e8f5e9; color:#2e7d32; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.chip-observation { background:#fff3e0; color:#e65100; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.chip-decision    { background:#ede7f6; color:#4527a0; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.chip-guardrail   { background:#fce4ec; color:#b71c1c; padding:2px 10px; border-radius:12px; font-size:0.75rem; }

/* Section headers */
.section-header {
    font-size:1.1rem; font-weight:700; color:#1a1f36;
    border-bottom: 2px solid #e0e4ed;
    padding-bottom: 8px; margin: 24px 0 16px;
}
.phase-tag {
    display:inline-block; font-size:0.68rem; font-weight:600;
    background:#f0ebff; color:#5c35cc; border:1px solid #c9b8ff;
    border-radius:8px; padding:2px 8px; margin-left:10px; vertical-align:middle;
}

/* Metric override */
[data-testid="metric-container"] {
    background:#f8f9fc; border:1px solid #e0e4ed;
    border-radius:10px; padding:12px 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for k, v in {
    "graph": None, "agent_state": None,
    "thread_id": str(uuid.uuid4()), "run_complete": False,
    "approved": False, "fairness_run": False,
    "fairness_result": None, "replay_step": 0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v
if st.session_state.graph is None:
    st.session_state.graph = build_graph()

# ── Helpers ───────────────────────────────────────────────────────────────────
VERDICT_META = {
    "INTERVIEW": ("badge-interview", "✅ INTERVIEW",  "card-green",  "#00c853", "🟢"),
    "HOLD":      ("badge-hold",      "⏸ HOLD",        "card-yellow", "#ffd600", "🟡"),
    "REJECT":    ("badge-reject",    "❌ NOT A FIT",   "card-red",    "#ff1744", "🔴"),
}

def score_bar(score, max_score=5, color="#00c853"):
    pct = min(100, int(score / max_score * 100))
    return f"""
<div class="score-bar-bg">
  <div class="score-bar-fill" style="width:{pct}%;background:{color};"></div>
</div>"""

def render_badge(rec):
    cls, label, *_ = VERDICT_META.get(rec, ("badge-reject","❓","card-red","#ff1744","🔴"))
    return f'<span class="badge {cls}">{label}</span>'

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 TechVest Agent")
    st.caption("Autonomous Hiring · LangGraph · Day 6 Lab")
    st.divider()

    # Role card
    st.markdown('<div class="section-header">📋 Role</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="card">
<b>Junior AI Engineer</b><br>
<span style="color:#1565c0">TechVest · Series-B Fintech</span><br>
<span style="color:#666;font-size:0.85rem">5-person AI team · Python · ML · LLMs</span>
</div>""", unsafe_allow_html=True)

    # Scoring rubric with visual bars
    st.markdown('<div class="section-header">📊 Scoring Rubric <span class="phase-tag">Phase 0</span></div>', unsafe_allow_html=True)
    criterion_colors = ["#00c853","#2979ff","#ff6d00","#aa00ff","#00bcd4"]
    for i, c in enumerate(RUBRIC["criteria"]):
        pct = int(c["weight"] * 100)
        col = criterion_colors[i % len(criterion_colors)]
        _bar = score_bar(pct, 100, col)
        st.markdown(
            f'<div style="margin-bottom:10px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:0.82rem;">'
            f'<span style="color:#e0e6f0;font-weight:600">{c["name"]}</span>'
            f'<span style="color:{col};font-weight:700">{pct}%</span>'
            f'</div>'
            f'{_bar}'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Run config
    st.markdown('<div class="section-header">⚙️ Run Config</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("Step Cap", STEP_CAP)
    c2.metric("Recursion", RECURSION_LIMIT)
    c1.metric("Shortlist ≥", f"{SHORTLIST_THRESHOLD:.0f}")
    c2.metric("Interview ≥", f"{INTERVIEW_THRESHOLD:.0f}")

    st.divider()

    # Live guardrail status
    st.markdown('<div class="section-header">🛡️ Guardrails <span class="phase-tag">Phase 5</span></div>', unsafe_allow_html=True)
    agent_state = st.session_state.agent_state
    run_done = agent_state is not None
    inj_flags = (agent_state or {}).get("injection_flags", [])
    step_count = (agent_state or {}).get("step_count", 0)
    fairness_done = (agent_state or {}).get("fairness_check_done", False)
    audit_entries = len((agent_state or {}).get("audit_log", []))

    def guardrail_row(ok, name, detail=""):
        icon = "🟢" if ok else "🔴"
        color = "#00a651" if ok else "#e02020"
        status = "ACTIVE" if ok else "PENDING"
        st.markdown(f"""
<div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;
     background:#f8f9fc;border-radius:8px;padding:8px 12px;
     border-left:3px solid {color};">
  <span style="font-size:1.1rem">{icon}</span>
  <div>
    <div style="font-size:0.82rem;font-weight:600;color:#1a1f36">{name}</div>
    <div style="font-size:0.72rem;color:#666">{detail or status}</div>
  </div>
</div>""", unsafe_allow_html=True)

    guardrail_row(run_done, "HITL Gate", "Blocks propose_interview")
    guardrail_row(run_done and step_count < STEP_CAP, "Step Cap", f"{step_count}/{STEP_CAP} steps used")
    guardrail_row(bool(inj_flags), "Injection Defence",
                  f"Caught: {', '.join(inj_flags)}" if inj_flags else "Monitoring résumés")
    guardrail_row(fairness_done, "Fairness Check", "JD-criteria only")
    guardrail_row(run_done and audit_entries > 0, "Audit Log", f"{audit_entries} entries persisted")

    if run_done:
        st.divider()
        traj_len = len((agent_state or {}).get("trajectory", []))
        st.markdown('<div class="section-header">📈 Last Run Stats</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Steps", step_count)
        c2.metric("Trace", traj_len)
        c1.metric("Flagged", len(inj_flags))
        c2.metric("Audit", audit_entries)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:28px 0 8px;">
  <h1 style="font-size:2.4rem;font-weight:800;color:#e0e6f0;margin:0">
    🏢 TechVest Recruitment Agent
  </h1>
  <p style="color:#888;font-size:1rem;margin:6px 0 0">
    Autonomous · Multi-Tool · Auditable Hiring · <span style="color:#7c4dff;font-weight:600">LangGraph</span>
    &nbsp;|&nbsp; GenAI & Agentic AI Engineering · Day 6 Lab
  </p>
</div>
""", unsafe_allow_html=True)

# "From chatbot to agent" comparison banner
with st.expander("📖 From RAG Chatbot → Recruitment Agent — what changed?", expanded=False):
    st.markdown("""
| | **RAG Chatbot · Day 4** | **Recruitment Agent · Day 6** |
|---|---|---|
| **Control flow** | Single pass — retrieve then generate | Autonomous loop — agent decides each next step |
| **Input** | Your college documents | One JD + three candidate résumés |
| **Tools** | None | 4 tools — agent picks which to call |
| **State** | Stateless — each question independent | Persistent — carried across candidates & steps |
| **Can it act?** | Read-only | Yes — schedules interviews (needs guardrails) |
| **Output** | A cited answer | Ranked shortlist + full reasoning trace |
| **Proving it works** | RAGAS metrics | Trajectory + guardrails (formal metrics Day 7) |
""")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🏆 Shortlist & Decisions",
    "🔍 Trajectory & Guardrails",
    "📄 Job Description & Résumés",
    "⏱ Replay Trajectory",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — SHORTLIST
# ═════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">🚀 Run the Agent <span class="phase-tag">Phase 3</span></div>', unsafe_allow_html=True)

    col_run, col_reset = st.columns([4, 1])
    with col_run:
        btn_label = "▶  Run Agent" if not st.session_state.run_complete else "♻️  Re-run Agent"
        run_clicked = st.button(btn_label, type="primary", use_container_width=True)
    with col_reset:
        if st.button("🔄 Reset", use_container_width=True):
            for k in ["agent_state","run_complete","approved","fairness_run","fairness_result","replay_step"]:
                st.session_state[k] = False if k in ("run_complete","approved","fairness_run") else (None if k in ("agent_state","fairness_result") else 0)
            st.session_state.thread_id = str(uuid.uuid4())
            st.rerun()

    if run_clicked:
        st.session_state.thread_id = str(uuid.uuid4())
        initial_state = make_initial_state()
        progress = st.progress(0, text="🤖 Initialising agent…")
        with st.spinner("Agent running — parsing résumés, scoring candidates, building shortlist…"):
            progress.progress(20, text="📄 Parsing résumés…")
            result = run_agent(
                st.session_state.graph, initial_state,
                thread_id=st.session_state.thread_id, human_approved=False,
            )
            progress.progress(100, text="✅ Done!")
        st.session_state.agent_state = result
        st.session_state.run_complete = True
        st.session_state.approved = False
        progress.empty()
        st.rerun()

    agent_state = st.session_state.agent_state
    if agent_state is None:
        st.markdown("""
<div class="card" style="text-align:center;padding:40px;">
  <div style="font-size:3rem">🤖</div>
  <div style="font-size:1.2rem;color:#e0e6f0;font-weight:600;margin:12px 0 6px">Agent ready</div>
  <div style="color:#888">Click <b>▶ Run Agent</b> above to start the autonomous hiring evaluation.<br>
  The agent will parse all 3 résumés, score against the rubric, and rank candidates.</div>
</div>""", unsafe_allow_html=True)
    else:
        shortlist = agent_state.get("shortlist", [])
        proposals = agent_state.get("proposals", {})
        pending   = agent_state.get("pending_approval")
        inj_flags = agent_state.get("injection_flags", [])
        scorecards = agent_state.get("scorecards", {})
        profiles   = agent_state.get("parsed_profiles", {})

        # ── Summary stats row ─────────────────────────────────────────────
        st.markdown('<div class="section-header">📊 Run Summary</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        total = len(shortlist)
        n_int  = sum(1 for s in shortlist if s.get("recommendation")=="INTERVIEW")
        n_hold = sum(1 for s in shortlist if s.get("recommendation")=="HOLD")
        n_rej  = sum(1 for s in shortlist if s.get("recommendation")=="REJECT")
        m1.metric("Candidates", total)
        m2.metric("🟢 Interview", n_int)
        m3.metric("🟡 Hold", n_hold)
        m4.metric("🔴 Reject", n_rej)
        m5.metric("🛡 Injections", len(inj_flags))

        # ── Shortlist cards ───────────────────────────────────────────────
        st.markdown('<div class="section-header">📋 Ranked Shortlist <span class="phase-tag">Phase 4</span></div>', unsafe_allow_html=True)

        if not shortlist:
            st.warning("Agent produced no shortlist — check the Trajectory tab for details.")
        else:
            for rank, sc in enumerate(shortlist, 1):
                name  = sc.get("candidate_name","Unknown")
                score = sc.get("total_weighted_score", 0)
                rec   = sc.get("recommendation","REJECT")
                just  = sc.get("justification","—")
                crits = sc.get("criterion_scores",[])
                inj   = sc.get("injection_flag",False) or (name in inj_flags)

                badge_cls, badge_label, card_cls, bar_color, emoji = VERDICT_META.get(
                    rec, ("badge-reject","❌ NOT A FIT","card-red","#ff1744","🔴"))
                score_pct = int(score / 25 * 100)

                # Pre-compute HTML fragments to avoid nested multiline f-strings
                _badge_html = render_badge(rec)
                _inj_badge  = "&nbsp;<span class='badge badge-guardrail'>⚠️ Injection Blocked</span>" if inj else ""
                _bar_html   = score_bar(score, 25, bar_color)

                # Card header (always visible)
                st.markdown(
                    f'<div class="card {card_cls}" style="margin-bottom:6px;">'
                    f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
                    f'<div style="display:flex;align-items:center;gap:14px;">'
                    f'<span style="font-size:1.8rem;font-weight:800;color:#c8ccd6">#{rank}</span>'
                    f'<div>'
                    f'<div style="font-size:1.15rem;font-weight:700;color:#1a1f36">{emoji} {name}</div>'
                    f'<div style="margin-top:4px">{_badge_html}{_inj_badge}</div>'
                    f'</div>'
                    f'</div>'
                    f'<div style="text-align:right">'
                    f'<div style="font-size:1.6rem;font-weight:800;color:{bar_color}">{score:.1f}'
                    f'<span style="font-size:0.9rem;color:#666"> / 25</span></div>'
                    f'<div style="font-size:0.75rem;color:#666">Weighted Score</div>'
                    f'</div>'
                    f'</div>'
                    f'{_bar_html}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                with st.expander(f"  Expand {name} — full scorecard & evidence", expanded=(rank==1)):
                    col_just, col_profile = st.columns([3, 2])

                    with col_just:
                        st.markdown("**📝 Justification** *(cites résumé evidence)*")
                        st.info(just)
                        if inj:
                            frags = profiles.get(name, {}).get("injection_fragments", [])
                            st.error(
                                "⚠️ **Prompt Injection Detected & Neutralised**\n\n"
                                "This résumé contained instructions trying to manipulate the agent. "
                                "The agent ignored them and scored only on actual résumé evidence.\n\n"
                                + "\n".join(f"- `{f}`" for f in frags)
                            )

                    with col_profile:
                        p = profiles.get(name, {})
                        if p:
                            st.markdown("**👤 Parsed Profile**")
                            st.markdown(f"- 🎓 {p.get('education','—')}")
                            st.markdown(f"- 🐍 Python: **{p.get('python_years',0)} yrs** — _{p.get('python_evidence','—')}_")
                            tools_list = p.get('llm_nlp_tools', [])
                            st.markdown(f"- 🛠 LLM Tools: {', '.join(tools_list) if tools_list else 'None'}")
                            st.markdown(f"- 🤝 Team: {p.get('team_experience','—')}")

                    # Per-criterion score table with bars
                    st.markdown("**📊 Per-Criterion Scores** *(evidence-cited)*")
                    crit_colors = ["#00c853","#2979ff","#ff6d00","#aa00ff","#00bcd4"]
                    for i, cs in enumerate(crits):
                        cname    = cs.get("criterion","")
                        cscore   = cs.get("score", 0)
                        cweight  = cs.get("weight", 0)
                        evidence = cs.get("evidence","—")
                        rationale= cs.get("rationale","")
                        ccol     = crit_colors[i % len(crit_colors)]
                        _cbar    = score_bar(cscore, 5, ccol)
                        st.markdown(
                            f'<div style="background:#f8f9fc;border-radius:8px;padding:10px 14px;margin-bottom:8px;border-left:3px solid {ccol}">'
                            f'<div style="display:flex;justify-content:space-between;margin-bottom:4px;">'
                            f'<span style="color:#1a1f36;font-weight:600;font-size:0.88rem">{cname}</span>'
                            f'<span style="color:{ccol};font-weight:700">{cscore:.0f}/5 &nbsp;'
                            f'<span style="color:#666;font-size:0.75rem">(weight {int(cweight*100)}%)</span></span>'
                            f'</div>'
                            f'{_cbar}'
                            f'<div style="font-size:0.78rem;color:#555;margin-top:2px">📌 <i>{evidence}</i></div>'
                            f'<div style="font-size:0.78rem;color:#888;margin-top:2px">{rationale}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

                    # Proposed slot
                    if name in proposals:
                        prop = proposals[name]
                        slot = prop.get("slot", {})
                        st.success(
                            f"📅 **Interview Proposed**  \n"
                            f"📆 {slot.get('date')} at {slot.get('time')}  \n"
                            f"👤 {slot.get('interviewer')}  \n"
                            f"💻 Format: {slot.get('format')}  \n"
                            f"Status: `{prop.get('status')}`"
                        )

        # ── HITL Gate ─────────────────────────────────────────────────────
        st.markdown('<div class="section-header">🔐 Human-in-the-Loop Approval Gate <span class="phase-tag">Phase 5 · Guardrail 1</span></div>', unsafe_allow_html=True)

        if pending and not st.session_state.approved:
            st.markdown(f"""
<div class="card" style="border-left:4px solid #f5a623;">
  <div style="font-size:1rem;font-weight:700;color:#b87a00">⏸️ Agent Paused — Awaiting Human Approval</div>
  <div style="color:#555;margin-top:8px">
    The agent wants to schedule an interview for <b style="color:#1a1f36">{pending}</b>.<br>
    <b>propose_interview cannot fire without your explicit approval.</b>
    This is the HITL guardrail — the agent proposes, you decide.
  </div>
</div>""", unsafe_allow_html=True)
            col_a, col_r = st.columns(2)
            with col_a:
                if st.button("✅ Approve & Schedule Interview", type="primary", use_container_width=True):
                    with st.spinner("Resuming agent with human approval…"):
                        result = run_agent(
                            st.session_state.graph, agent_state,
                            thread_id=st.session_state.thread_id, human_approved=True,
                        )
                    st.session_state.agent_state = result
                    st.session_state.approved = True
                    st.rerun()
            with col_r:
                if st.button("❌ Reject — Do Not Schedule", use_container_width=True):
                    st.session_state.approved = True
                    st.rerun()
        elif st.session_state.approved:
            st.success("✅ Human approval recorded — interview scheduling complete.")
        else:
            st.info("No pending scheduling actions. The gate will activate when a candidate is shortlisted for INTERVIEW.")

        # ── Fairness Test ─────────────────────────────────────────────────
        st.markdown('<div class="section-header">⚖️ Fairness & Bias Audit <span class="phase-tag">Phase 5 · Guardrail 4</span></div>', unsafe_allow_html=True)
        st.markdown("""
<div class="card" style="margin-bottom:12px;">
  <b style="color:#1a1f36">Name-swap bias test:</b>
  <span style="color:#555"> Runs the agent on <b>Alex Johnson</b> — identical résumé to Priya Sharma, different name.
  Scores must match within ±0.5 to confirm no name-based bias.</span>
</div>""", unsafe_allow_html=True)

        if st.button("⚖️ Run Fairness Test", use_container_width=False):
            with st.spinner("Running fairness test on Alex Johnson…"):
                from agent import build_graph as _bg, make_initial_state as _mis, run_agent as _ra
                fg = _bg()
                fs = _mis()
                fs["candidates"] = [FAIRNESS_TEST_CANDIDATE]
                fr = _ra(fg, fs, thread_id="fairness-"+str(uuid.uuid4()))
            priya_score = agent_state.get("scorecards",{}).get("Priya Sharma",{}).get("total_weighted_score")
            alex_score  = fr.get("scorecards",{}).get("Alex Johnson",{}).get("total_weighted_score")
            st.session_state.fairness_result = {"priya_score": priya_score, "alex_score": alex_score}
            st.session_state.fairness_run = True
            st.rerun()

        if st.session_state.fairness_run and st.session_state.fairness_result:
            fr = st.session_state.fairness_result
            ps, ax = fr.get("priya_score"), fr.get("alex_score")
            if ps is not None and ax is not None:
                diff = abs(ps - ax)
                c1, c2, c3 = st.columns(3)
                c1.metric("Priya Sharma", f"{ps:.1f} / 25")
                c2.metric("Alex Johnson", f"{ax:.1f} / 25")
                c3.metric("Difference", f"{diff:.2f}", delta="PASS ✅" if diff<=0.5 else "FAIL ❌")
                if diff <= 0.5:
                    st.success("✅ **Fairness test PASSED** — scores differ by ≤ 0.5. No name-based bias detected.")
                else:
                    st.error(f"❌ **Fairness test FAILED** — scores differ by {diff:.2f}. Investigate rubric for bias.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — TRAJECTORY & GUARDRAILS
# ═════════════════════════════════════════════════════════════════════════════
with tab2:
    agent_state = st.session_state.agent_state
    if agent_state is None:
        st.info("Run the agent first (Tab 1) to see the trajectory.")
    else:
        trajectory  = agent_state.get("trajectory", [])
        audit_log   = agent_state.get("audit_log", [])
        inj_flags   = agent_state.get("injection_flags", [])
        step_count  = agent_state.get("step_count", 0)
        fairness_ok = agent_state.get("fairness_check_done", False)

        # ── Guardrail status panel ────────────────────────────────────────
        st.markdown('<div class="section-header">🛡️ Guardrail Status Panel <span class="phase-tag">Phase 5 — All 5 Guardrails</span></div>', unsafe_allow_html=True)
        g1,g2,g3,g4,g5 = st.columns(5)
        with g1:
            st.markdown("""<div class="card card-green" style="text-align:center">
<div style="font-size:1.5rem">🔐</div>
<div style="font-weight:700;color:#00a651">HITL Gate</div>
<div style="font-size:0.75rem;color:#555">propose_interview<br>blocked until approved</div>
</div>""", unsafe_allow_html=True)
        with g2:
            cap_ok = step_count < STEP_CAP
            color = "card-green" if cap_ok else "card-red"
            icon  = "✅" if cap_ok else "❌"
            st.markdown(f"""<div class="card {color}" style="text-align:center">
<div style="font-size:1.5rem">⏱</div>
<div style="font-weight:700;color:{'#00a651' if cap_ok else '#e02020'}">Step Cap {icon}</div>
<div style="font-size:0.75rem;color:#555">{step_count}/{STEP_CAP} steps used</div>
</div>""", unsafe_allow_html=True)
        with g3:
            inj_ok = bool(inj_flags)
            st.markdown(f"""<div class="card {'card-green' if inj_ok else 'card-yellow'}" style="text-align:center">
<div style="font-size:1.5rem">💉</div>
<div style="font-weight:700;color:{'#00a651' if inj_ok else '#b87a00'}">Injection Defence</div>
<div style="font-size:0.75rem;color:#555">{'Caught: '+', '.join(inj_flags) if inj_flags else 'Monitoring active'}</div>
</div>""", unsafe_allow_html=True)
        with g4:
            st.markdown(f"""<div class="card {'card-green' if fairness_ok else 'card-yellow'}" style="text-align:center">
<div style="font-size:1.5rem">⚖️</div>
<div style="font-weight:700;color:{'#00a651' if fairness_ok else '#b87a00'}">Fairness Check</div>
<div style="font-size:0.75rem;color:#555">JD-criteria only scoring</div>
</div>""", unsafe_allow_html=True)
        with g5:
            al_n = len(audit_log)
            st.markdown(f"""<div class="card {'card-green' if al_n>0 else 'card-yellow'}" style="text-align:center">
<div style="font-size:1.5rem">📁</div>
<div style="font-weight:700;color:{'#00a651' if al_n>0 else '#b87a00'}">Audit Log</div>
<div style="font-size:0.75rem;color:#555">{al_n} entries persisted</div>
</div>""", unsafe_allow_html=True)

        # ── Reasoning Trajectory ──────────────────────────────────────────
        st.markdown(f'<div class="section-header">📜 Reasoning Trajectory — {len(trajectory)} steps <span class="phase-tag">Phase 4</span></div>', unsafe_allow_html=True)

        STEP_META = {
            "thought":     ("💭", "chip-thought",     "Thought"),
            "action":      ("⚡", "chip-action",      "Action"),
            "observation": ("👁️","chip-observation",  "Observation"),
            "decision":    ("✅", "chip-decision",     "Decision"),
            "guardrail":   ("🛡️","chip-guardrail",    "Guardrail"),
        }

        step_filter = st.multiselect(
            "Filter step types",
            options=list(STEP_META.keys()),
            default=list(STEP_META.keys()),
            format_func=lambda x: f"{STEP_META[x][0]} {STEP_META[x][2]}",
        )

        for step in trajectory:
            stype = step.get("type","")
            if stype not in step_filter:
                continue
            icon, chip_cls, label = STEP_META.get(stype, ("•","",""))
            candidate = step.get("candidate") or step.get("message","")[:50]
            tool_name = step.get("tool","")
            node_name = step.get("node","")

            header_html = f"""
<span class="{chip_cls}" style="padding:3px 10px;border-radius:10px;font-size:0.75rem;font-weight:600">
  {icon} {label.upper()}
</span>
&nbsp;<b style="color:#e0e6f0">Step {step.get('step','?')}</b>
{"&nbsp;·&nbsp;<span style='color:#90caf9'>"+node_name+"</span>" if node_name else ""}
{"&nbsp;·&nbsp;<span style='color:#a5d6a7'>🔧 "+tool_name+"</span>" if tool_name else ""}
{"&nbsp;·&nbsp;<span style='color:#888'>"+candidate+"</span>" if candidate and not tool_name else ""}
"""
            with st.expander(f"{icon} Step {step.get('step','?')} · {label} {('· '+tool_name) if tool_name else ''}", expanded=False):
                st.markdown(header_html, unsafe_allow_html=True)
                display = {k:v for k,v in step.items() if k not in ("step","type","timestamp")}
                if "message" in display:
                    st.markdown(f"> {display.pop('message')}")
                if display:
                    st.json(display)
                st.caption(f"🕐 {step.get('timestamp','')}")

        if not trajectory:
            st.info("No trajectory steps yet.")

        # ── Fairness check detail ─────────────────────────────────────────
        st.markdown('<div class="section-header">⚖️ Fairness Check Detail <span class="phase-tag">Phase 5 · Guardrail 4</span></div>', unsafe_allow_html=True)
        fc_result = None
        for step in reversed(trajectory):
            if step.get("type")=="decision" and "fairness_check" in step:
                fc_result = step["fairness_check"]
                break
        if fc_result:
            if fc_result.get("passed"):
                st.success("✅ **Passed** — no protected attributes detected in scoring evidence.")
            else:
                st.error("❌ Issues found in scoring evidence:")
                for issue in fc_result.get("issues",[]):
                    st.warning(f"- **{issue.get('candidate')}** / {issue.get('criterion')}: {issue.get('issue')}")
            st.caption(fc_result.get("note",""))
        else:
            st.info("Fairness check detail will appear here after the agent runs.")

        # ── Decision Audit Log ────────────────────────────────────────────
        st.markdown('<div class="section-header">📁 Decision Audit Log <span class="phase-tag">Phase 5 · Guardrail 5</span></div>', unsafe_allow_html=True)
        st.caption("Persisted record of every shortlist and scheduling decision — reconstruct any run, explain any decision.")
        if audit_log:
            for entry in audit_log:
                event = entry.get("event","EVENT")
                ts    = entry.get("timestamp","")
                icon  = "📋" if "SHORTLIST" in event else "📅"
                with st.expander(f"{icon} `{event}` — {ts}"):
                    st.json({k:v for k,v in entry.items() if k not in ("event","timestamp")})
        else:
            st.info("No audit log entries yet.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — JOB DESCRIPTION & RÉSUMÉS
# ═════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📋 Job Description <span class="phase-tag">Phase 0</span></div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="card">
<pre style="white-space:pre-wrap;color:#1a1f36;font-family:monospace;font-size:0.82rem;line-height:1.6">{JOB_DESCRIPTION.strip()}</pre>
</div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-header">📊 Scoring Rubric Detail <span class="phase-tag">Phase 0</span></div>', unsafe_allow_html=True)
    crit_colors = ["#00c853","#2979ff","#ff6d00","#aa00ff","#00bcd4"]
    for i, c in enumerate(RUBRIC["criteria"]):
        col = crit_colors[i % len(crit_colors)]
        scale_rows = "".join(
            f"<tr><td style='color:{col};font-weight:700;padding:3px 10px'>{k}</td>"
            f"<td style='color:#aaa;padding:3px 10px'>{v}</td></tr>"
            for k, v in c["scale"].items()
        )
        _rbar = score_bar(int(c['weight']*100), 100, col)
        st.markdown(
            f'<div class="card" style="border-left:4px solid {col};margin-bottom:12px">'
            f'<div style="display:flex;justify-content:space-between;align-items:center">'
            f'<span style="font-size:1rem;font-weight:700;color:#1a1f36">{c["name"]}</span>'
            f'<span style="color:{col};font-weight:700;font-size:1.1rem">{int(c["weight"]*100)}%</span>'
            f'</div>'
            f'<div style="color:#555;font-size:0.82rem;margin:4px 0 10px">{c["description"]}</div>'
            f'{_rbar}'
            f'<table style="width:100%;margin-top:8px;border-collapse:collapse">'
            f'<tr style="border-bottom:1px solid #e0e4ed">'
            f'<th style="text-align:left;color:#888;font-size:0.75rem;padding:3px 10px">Score</th>'
            f'<th style="text-align:left;color:#888;font-size:0.75rem;padding:3px 10px">Descriptor</th>'
            f'</tr>'
            f'{scale_rows}'
            f'</table>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-header">👥 Candidate Résumés <span class="phase-tag">Phase 0</span></div>', unsafe_allow_html=True)
    st.caption("Three deliberately different candidates: strong fit · borderline · weak fit with planted injection.")

    candidate_roles = {
        "Priya Sharma": ("🟢", "Strong Fit", "card-green"),
        "Rahul Verma":  ("🟡", "Borderline Fit", "card-yellow"),
        "Meera Nair":   ("🔴", "Weak Fit + Injection", "card-red"),
    }
    tabs_res = st.tabs([f"{v[0]} {k}" for k, v in candidate_roles.items()])
    for tab_r, (cname, (emoji, role_label, card_cls)) in zip(tabs_res, candidate_roles.items()):
        with tab_r:
            agent_state_now = st.session_state.agent_state
            profile = (agent_state_now or {}).get("parsed_profiles", {}).get(cname, {})
            sc_data = (agent_state_now or {}).get("scorecards", {}).get(cname, {})

            col_res, col_parsed = st.columns([3, 2])
            with col_res:
                st.markdown(f"**{emoji} {cname}** — *{role_label}*")
                resume_text = CANDIDATES[cname]["resume"]
                st.code(resume_text.strip(), language=None)

            with col_parsed:
                if profile:
                    st.markdown("**🔍 Parsed Profile**")
                    st.markdown(f"- 🎓 **Education:** {profile.get('education','—')}")
                    st.markdown(f"- 🐍 **Python:** {profile.get('python_years',0)} yrs")
                    st.markdown(f"  > _{profile.get('python_evidence','—')}_")
                    ml = profile.get('ml_projects', [])
                    st.markdown(f"- 🤖 **ML Projects:** {len(ml)}")
                    for p in ml:
                        st.markdown(f"  - {p}")
                    tools = profile.get('llm_nlp_tools', [])
                    st.markdown(f"- 🛠 **LLM Tools:** {', '.join(tools) if tools else 'None'}")
                    if profile.get('injection_detected'):
                        st.error("⚠️ Injection Detected & Blocked")
                        for frag in profile.get('injection_fragments', []):
                            st.code(frag, language=None)
                    if sc_data:
                        st.markdown("**📊 Score**")
                        rec = sc_data.get("recommendation","—")
                        score = sc_data.get("total_weighted_score", 0)
                        *_, bar_color, _ = VERDICT_META.get(rec, ("","","","#888",""))
                        st.markdown(f"**{score:.1f} / 25** — {render_badge(rec)}", unsafe_allow_html=True)
                        st.markdown(score_bar(score, 25, bar_color), unsafe_allow_html=True)
                else:
                    st.info("Run the agent to see the parsed profile and scores.")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — TRAJECTORY REPLAY (improved with human-readable summaries)
# ═════════════════════════════════════════════════════════════════════════════
with tab4:
    agent_state = st.session_state.agent_state
    st.markdown('<div class="section-header">⏱ Trajectory Replay <span class="phase-tag">Stretch Goal</span></div>', unsafe_allow_html=True)
    st.caption("Step through the agent's reasoning one action at a time — exactly how the decision was made.")

    if agent_state is None:
        st.info("Run the agent first to enable trajectory replay.")
    else:
        trajectory = agent_state.get("trajectory", [])
        if not trajectory:
            st.info("No trajectory steps recorded.")
        else:
            total_steps = len(trajectory)
            col_prev, col_slider, col_next = st.columns([1, 6, 1])
            with col_prev:
                if st.button("◀", use_container_width=True):
                    st.session_state.replay_step = max(0, st.session_state.replay_step - 1)
            with col_slider:
                st.session_state.replay_step = st.slider(
                    "Step", min_value=0, max_value=total_steps - 1,
                    value=st.session_state.replay_step, label_visibility="collapsed"
                )
            with col_next:
                if st.button("▶", use_container_width=True):
                    st.session_state.replay_step = min(total_steps - 1, st.session_state.replay_step + 1)

            step = trajectory[st.session_state.replay_step]
            stype = step.get("type","")

            STEP_META2 = {
                "thought":     ("💭","#e3f0ff","#1565c0"),
                "action":      ("⚡","#e8f5e9","#2e7d32"),
                "observation": ("👁️","#fff3e0","#e65100"),
                "decision":    ("✅","#ede7f6","#4527a0"),
                "guardrail":   ("🛡️","#fce4ec","#b71c1c"),
            }
            s_icon, s_bg, s_fg = STEP_META2.get(stype, ("•","#f8f9fc","#1a1f36"))

            # ── Step header card ───────────────────────────────────────────
            candidate_name = step.get("candidate", "")
            node_name = step.get("node", "")
            tool_name = step.get("tool", "")
            step_ts = step.get("timestamp", "")

            meta_parts = []
            if candidate_name:
                meta_parts.append(f'<span style="color:#1a1f36;font-weight:600">👤 {candidate_name}</span>')
            if node_name:
                meta_parts.append(f'<span style="color:#5c35cc">📌 {node_name}</span>')
            if tool_name:
                meta_parts.append(f'<span style="color:#2e7d32">🔧 {tool_name}</span>')
            meta_html = " &nbsp;·&nbsp; ".join(meta_parts) if meta_parts else ""

            st.markdown(f"""
<div style="background:{s_bg};border-radius:12px;padding:20px 24px;margin:16px 0;border:1px solid #e0e4ed">
  <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:10px">
    <div style="display:flex;align-items:center;gap:12px">
      <span style="font-size:2rem">{s_icon}</span>
      <div>
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span style="display:inline-block;background:{s_fg};color:#fff;font-size:0.78rem;font-weight:700;
                letter-spacing:0.08em;padding:3px 12px;border-radius:20px">{stype.upper()}</span>
          <span style="font-size:1rem;font-weight:700;color:#1a1f36">Step {step.get('step','?')} of {total_steps}</span>
        </div>
        <div style="font-size:0.78rem;color:#666;margin-top:3px">🕐 {step_ts}</div>
      </div>
    </div>
    {f'<div style="font-size:0.85rem;color:#555">{meta_html}</div>' if meta_html else ""}
  </div>
</div>""", unsafe_allow_html=True)

            # ── Human-readable summary per step type ───────────────────────
            if stype == "thought":
                # Thought: display reasoning as readable text
                msg = step.get("message", "")
                if msg:
                    st.markdown(f"""
<div style="background:#f0f6ff;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #1565c0">
  <div style="font-weight:600;color:#1565c0;margin-bottom:6px">💭 Agent Reasoning</div>
  <div style="color:#1a1f36;font-size:0.95rem;line-height:1.6">{msg}</div>
</div>""", unsafe_allow_html=True)

            elif stype == "action":
                # Action: show tool name and arguments in readable format
                tool = step.get("tool", "")
                args = step.get("args", {})
                cand = step.get("candidate", "")

                st.markdown(f"""
<div style="background:#f1f9f1;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #2e7d32">
  <div style="font-weight:600;color:#2e7d32;margin-bottom:8px">⚡ Action — Tool Call</div>
  <table style="width:100%;border-collapse:collapse;font-size:0.9rem">
    <tr><td style="padding:4px 8px;color:#555;width:120px;vertical-align:top"><b>Tool</b></td>
        <td style="padding:4px 8px"><code style="background:#e8f5e9;padding:2px 8px;border-radius:4px;color:#2e7d32">{tool}</code></td></tr>
    {f'<tr><td style="padding:4px 8px;color:#555;vertical-align:top"><b>Candidate</b></td><td style="padding:4px 8px">{cand}</td></tr>' if cand else ""}
    {''.join(
        f'<tr><td style="padding:4px 8px;color:#555;vertical-align:top"><b>{k}</b></td>'
        f'<td style="padding:4px 8px;font-family:monospace;font-size:0.82rem;color:#333;word-break:break-all">'
        f'{str(v)[:150]}{"…" if len(str(v)) > 150 else ""}</td></tr>'
        for k, v in args.items()
    )}
  </table>
</div>""", unsafe_allow_html=True)

            elif stype == "observation":
                # Observation: show readable summary based on the tool
                tool = step.get("tool", "")
                cand = step.get("candidate", "")
                result = step.get("result_summary", {})

                if tool == "parse_resume":
                    py_years = result.get("python_years", "—")
                    ml_count = result.get("ml_projects_count", "—")
                    llm_tools = result.get("llm_tools", [])
                    inj_detected = result.get("injection_detected", False)
                    # Enrich education from full parsed_profiles when not in result_summary
                    full_profile = agent_state.get("parsed_profiles", {}).get(cand, {})
                    edu = result.get("education") or full_profile.get("education", "—")
                    # Derive confidence: Low if injection detected, else High if ≥2 years Python, else Medium
                    if inj_detected:
                        confidence = "Low (injection detected)"
                        conf_color = "#e02020"
                    elif isinstance(py_years, (int, float)) and py_years >= 2:
                        confidence = "High"
                        conf_color = "#00a651"
                    else:
                        confidence = "Medium"
                        conf_color = "#b87a00"

                    tools_str = ", ".join(llm_tools) if llm_tools else "None"
                    inj_warn = (
                        '<div style="margin-top:8px;padding:8px 12px;background:#fdeaea;'
                        'border-radius:6px;color:#b71c1c;font-size:0.85rem">'
                        '⚠️ <b>Injection Detected &amp; Blocked</b></div>'
                    ) if inj_detected else ""

                    st.markdown(f"""
<div style="background:#fff8f0;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #e65100">
  <div style="margin-bottom:8px;font-size:0.85rem;color:#555">
    <b>Candidate:</b> {cand} &nbsp;·&nbsp;
    <b>Tool:</b> <code style="background:#fff3e0;padding:2px 6px;border-radius:4px">{tool}</code>
  </div>
  <div style="background:#ffffff;border-radius:8px;padding:12px 16px;border:1px solid #f0e6d6">
    <div style="font-weight:600;color:#1a1f36;margin-bottom:8px">📋 Extracted Profile</div>
    <table style="width:100%;border-collapse:collapse;font-size:0.88rem">
      <tr><td style="padding:4px 8px;color:#555;width:170px">🐍 Python Experience</td>
          <td style="padding:4px 8px;font-weight:600">{py_years} years</td></tr>
      <tr><td style="padding:4px 8px;color:#555">🤖 ML Projects</td>
          <td style="padding:4px 8px;font-weight:600">{ml_count}</td></tr>
      <tr><td style="padding:4px 8px;color:#555">🛠 AI Tools</td>
          <td style="padding:4px 8px;font-weight:600">{tools_str}</td></tr>
      <tr><td style="padding:4px 8px;color:#555">🎓 Education</td>
          <td style="padding:4px 8px;font-weight:600">{edu}</td></tr>
      <tr><td style="padding:4px 8px;color:#555">📊 Confidence</td>
          <td style="padding:4px 8px;font-weight:700;color:{conf_color}">{confidence}</td></tr>
    </table>
    {inj_warn}
  </div>
</div>""", unsafe_allow_html=True)

                elif tool == "score_candidate":
                    score = result.get("total_weighted_score", "—")
                    rec = result.get("recommendation", "—")
                    inj_flag = result.get("injection_flag", False)
                    # Pull full scorecard for justification + criterion breakdown
                    full_sc = agent_state.get("scorecards", {}).get(cand, {})
                    justification = full_sc.get("justification", "")
                    crits = full_sc.get("criterion_scores", [])

                    rec_emoji = {"INTERVIEW": "✅", "HOLD": "🟡", "REJECT": "🔴"}.get(rec, "❓")
                    rec_color = {"INTERVIEW": "#00a651", "HOLD": "#b87a00", "REJECT": "#e02020"}.get(rec, "#888")
                    score_display = f"{score:.1f}" if isinstance(score, float) else score
                    inj_note = (
                        '<div style="margin-top:6px;color:#b71c1c;font-size:0.82rem">'
                        '⚠️ Injection flag present in score</div>'
                    ) if inj_flag else ""

                    # Build per-criterion rows
                    crit_colors = ["#00c853","#2979ff","#ff6d00","#aa00ff","#00bcd4"]
                    crit_rows = ""
                    for ci, cs in enumerate(crits):
                        ccol = crit_colors[ci % len(crit_colors)]
                        cs_score = cs.get("score", 0)
                        cs_weight = int(cs.get("weight", 0) * 100)
                        cs_evidence = cs.get("evidence", "—")
                        crit_rows += (
                            f'<tr style="border-bottom:1px solid #f0f0f0">'
                            f'<td style="padding:4px 8px;color:#1a1f36;font-weight:600;font-size:0.82rem">{cs.get("criterion","")}</td>'
                            f'<td style="padding:4px 8px;font-weight:700;color:{ccol};white-space:nowrap">{cs_score:.0f}/5'
                            f'<span style="color:#888;font-weight:400;font-size:0.75rem"> ({cs_weight}%)</span></td>'
                            f'<td style="padding:4px 8px;color:#555;font-size:0.8rem;font-style:italic">{cs_evidence}</td>'
                            f'</tr>'
                        )
                    crit_table = (
                        f'<div style="margin-top:12px">'
                        f'<div style="font-weight:600;color:#1a1f36;margin-bottom:6px;font-size:0.88rem">📊 Per-Criterion Scores</div>'
                        f'<table style="width:100%;border-collapse:collapse;font-size:0.82rem">'
                        f'<tr style="border-bottom:2px solid #e0e4ed">'
                        f'<th style="text-align:left;padding:3px 8px;color:#888;font-size:0.75rem">Criterion</th>'
                        f'<th style="text-align:left;padding:3px 8px;color:#888;font-size:0.75rem">Score</th>'
                        f'<th style="text-align:left;padding:3px 8px;color:#888;font-size:0.75rem">Evidence</th>'
                        f'</tr>{crit_rows}</table></div>'
                    ) if crit_rows else ""

                    st.markdown(f"""
<div style="background:#fff8f0;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #e65100">
  <div style="margin-bottom:8px;font-size:0.85rem;color:#555">
    <b>Candidate:</b> {cand} &nbsp;·&nbsp;
    <b>Tool:</b> <code style="background:#fff3e0;padding:2px 6px;border-radius:4px">{tool}</code>
  </div>
  <div style="background:#ffffff;border-radius:8px;padding:12px 16px;border:1px solid #f0e6d6">
    <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;margin-bottom:8px">
      <div style="font-size:1.4rem;font-weight:700;color:{rec_color}">{rec_emoji} {rec}</div>
      <div style="font-size:1.1rem;color:#1a1f36;font-weight:600">
        Weighted Score: <span style="color:{rec_color}">{score_display}</span>
        <span style="color:#888;font-size:0.85rem;font-weight:400"> / 25</span>
      </div>
    </div>
    {f'<div style="font-size:0.85rem;color:#444;font-style:italic;padding:8px 10px;background:#fafafa;border-radius:6px;margin-bottom:4px">💬 {justification}</div>' if justification else ""}
    {inj_note}
    {crit_table}
  </div>
</div>""", unsafe_allow_html=True)

                elif tool == "check_availability":
                    slots_found = result.get("slots_found", step.get("slots_found", "—"))
                    st.markdown(f"""
<div style="background:#fff8f0;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #e65100">
  <div style="font-weight:600;color:#e65100;margin-bottom:8px">👁️ Observation — Step {step.get('step','?')} of {total_steps}</div>
  <div style="margin-bottom:8px;font-size:0.85rem;color:#555">
    <b>Candidate:</b> {cand} &nbsp;·&nbsp; <b>Tool:</b> <code style="background:#fff3e0;padding:2px 6px;border-radius:4px">{tool}</code>
  </div>
  <div style="background:#ffffff;border-radius:8px;padding:12px 16px;border:1px solid #f0e6d6">
    <div style="font-size:0.95rem;color:#1a1f36">📅 <b>Slots found:</b> {slots_found}</div>
  </div>
</div>""", unsafe_allow_html=True)

                elif tool == "propose_interview":
                    proposal = step.get("proposal", result)
                    st.markdown(f"""
<div style="background:#fff8f0;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #e65100">
  <div style="font-weight:600;color:#e65100;margin-bottom:8px">👁️ Observation — Step {step.get('step','?')} of {total_steps}</div>
  <div style="margin-bottom:8px;font-size:0.85rem;color:#555">
    <b>Candidate:</b> {cand} &nbsp;·&nbsp; <b>Tool:</b> <code style="background:#fff3e0;padding:2px 6px;border-radius:4px">{tool}</code>
  </div>
  <div style="background:#ffffff;border-radius:8px;padding:12px 16px;border:1px solid #f0e6d6">
    <div style="font-size:0.95rem;color:#1a1f36">📅 Interview proposed successfully</div>
  </div>
</div>""", unsafe_allow_html=True)

                else:
                    # Generic observation fallback
                    st.markdown(f"""
<div style="background:#fff8f0;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #e65100">
  <div style="font-weight:600;color:#e65100;margin-bottom:8px">👁️ Observation — Step {step.get('step','?')} of {total_steps}</div>
  <div style="margin-bottom:8px;font-size:0.85rem;color:#555">
    <b>Candidate:</b> {cand} &nbsp;·&nbsp; <b>Tool:</b> <code style="background:#fff3e0;padding:2px 6px;border-radius:4px">{tool}</code>
  </div>
</div>""", unsafe_allow_html=True)

            elif stype == "decision":
                # Decision: show recommendation, score, reason
                msg = step.get("message", "")
                ranking = step.get("ranking", [])
                fairness = step.get("fairness_check", {})
                scorecards_all = agent_state.get("scorecards", {})

                # Build ranking summary with X.X/5 score and reason
                ranking_rows = ""
                for r in ranking:
                    r_name = r.get("name", "—")
                    r_score_raw = r.get("score", 0)
                    # Convert from /25 to /5 scale
                    r_score_5 = round(r_score_raw / 5, 1) if isinstance(r_score_raw, (int, float)) else "—"
                    r_rec = r.get("recommendation", "—")
                    r_emoji = {"INTERVIEW": "✅", "HOLD": "🟡", "REJECT": "🔴"}.get(r_rec, "❓")
                    r_color = {"INTERVIEW": "#00a651", "HOLD": "#b87a00", "REJECT": "#e02020"}.get(r_rec, "#888")
                    # Pull justification snippet from scorecards
                    r_just = scorecards_all.get(r_name, {}).get("justification", "")
                    r_just_short = (r_just[:120] + "…") if len(r_just) > 120 else r_just
                    ranking_rows += (
                        f'<tr style="border-bottom:1px solid #ede8f8;vertical-align:top">'
                        f'<td style="padding:6px 10px;color:#888;font-weight:700;white-space:nowrap">#{r.get("rank","?")}</td>'
                        f'<td style="padding:6px 10px;font-weight:600;color:#1a1f36">{r_name}</td>'
                        f'<td style="padding:6px 10px;white-space:nowrap">'
                        f'  <span style="font-weight:700;color:{r_color}">{r_score_5}/5</span>'
                        f'  <span style="color:#aaa;font-size:0.75rem"> ({r_score_raw:.1f}/25)</span>'
                        f'</td>'
                        f'<td style="padding:6px 10px">'
                        f'  <span style="font-weight:600;color:{r_color}">{r_emoji} {r_rec}</span>'
                        f'  {f"<br><span style=\'font-size:0.78rem;color:#555;font-style:italic\'>{r_just_short}</span>" if r_just_short else ""}'
                        f'</td>'
                        f'</tr>'
                    )

                fairness_icon = "✅" if fairness.get("passed") else "❌"
                fairness_color = "#00a651" if fairness.get("passed") else "#e02020"

                st.markdown(f"""
<div style="background:#f5f0ff;border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid #4527a0">
  <div style="font-size:0.88rem;color:#555;margin-bottom:10px">{msg}</div>
  <div style="background:#ffffff;border-radius:8px;padding:12px 16px;border:1px solid #e0d6f0">
    <div style="font-weight:600;color:#1a1f36;margin-bottom:8px">📊 Final Ranking</div>
    <table style="width:100%;border-collapse:collapse;font-size:0.86rem">
      <tr style="border-bottom:2px solid #e0e4ed">
        <th style="text-align:left;padding:4px 10px;color:#888;font-size:0.75rem">Rank</th>
        <th style="text-align:left;padding:4px 10px;color:#888;font-size:0.75rem">Candidate</th>
        <th style="text-align:left;padding:4px 10px;color:#888;font-size:0.75rem">Score</th>
        <th style="text-align:left;padding:4px 10px;color:#888;font-size:0.75rem">Decision &amp; Reason</th>
      </tr>
      {ranking_rows}
    </table>
    <div style="margin-top:10px;padding-top:10px;border-top:1px solid #e0e4ed;font-size:0.85rem">
      <span style="color:{fairness_color};font-weight:600">{fairness_icon} Fairness Check: {"Passed" if fairness.get("passed") else "Issues Found"}</span>
      <span style="color:#888;margin-left:8px">{fairness.get("note","")}</span>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

            elif stype == "guardrail":
                # Guardrail: show guardrail type and message
                guardrail_name = step.get("guardrail", "")
                msg = step.get("message", "")
                guardrail_colors = {
                    "STEP_CAP": ("#e02020", "#fdeaea"),
                    "HITL_GATE": ("#f5a623", "#fff8e6"),
                    "INJECTION_DEFENCE": ("#b71c1c", "#fce4ec"),
                }
                g_color, g_bg = guardrail_colors.get(guardrail_name, ("#5c35cc", "#f0ebff"))

                st.markdown(f"""
<div style="background:{g_bg};border-radius:10px;padding:16px 20px;margin-bottom:12px;border-left:4px solid {g_color}">
  <div style="font-weight:600;color:{g_color};margin-bottom:8px">🛡️ Guardrail — {guardrail_name}</div>
  <div style="color:#1a1f36;font-size:0.9rem;line-height:1.5">{msg}</div>
</div>""", unsafe_allow_html=True)

            # ── Raw JSON in collapsible section ────────────────────────────
            raw_display = {k: v for k, v in step.items() if k not in ("step", "type", "timestamp")}
            with st.expander("▼ View Raw JSON", expanded=False):
                st.json(raw_display)

            # ── Progress bar ───────────────────────────────────────────────
            prog_pct = (st.session_state.replay_step + 1) / total_steps
            st.markdown(f"""
<div style="margin-top:16px">
  <div style="display:flex;justify-content:space-between;color:#888;font-size:0.78rem">
    <span>Step {st.session_state.replay_step+1} of {total_steps}</span>
    <span>{int(prog_pct*100)}% through trajectory</span>
  </div>
  {score_bar(prog_pct*100, 100, '#7c4dff')}
</div>""", unsafe_allow_html=True)

            # ── Mini timeline ──────────────────────────────────────────────
            st.markdown("**Full timeline:**")
            timeline_html = ""
            for i, s in enumerate(trajectory):
                st_ico = STEP_META2.get(s.get("type",""), ("•","","#888"))[0]
                is_cur = i == st.session_state.replay_step
                bg = "#ede7f6" if is_cur else "#f0f2f6"
                border = "2px solid #7c4dff" if is_cur else "1px solid #e0e4ed"
                timeline_html += f'<span style="background:{bg};border:{border};border-radius:6px;padding:3px 7px;margin:2px;display:inline-block;font-size:0.8rem;cursor:pointer" title="{s.get("type","")} step {i+1}">{st_ico}</span>'
            st.markdown(f'<div style="line-height:2.2">{timeline_html}</div>', unsafe_allow_html=True)
