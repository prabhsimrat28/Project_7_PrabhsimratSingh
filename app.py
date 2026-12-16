import re
import time
import uuid
import streamlit as st
from langgraph.types import Command

from src.agents.graph import workflow, get_all_threads, delete_thread
from src.agents.resolver import format_source_path


# ========================= Thread & State Helpers =========================

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    # Avoid creating duplicate empty chats when already on a fresh empty chat
    if not st.session_state.get("message_history"):
        st.session_state["pending_hitl"] = None
        return
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["pending_hitl"] = None


def delete_conversation(thread_id: str) -> None:
    """Delete a conversation from SQLite and update active UI session state."""
    delete_thread(thread_id)
    st.session_state["chat_threads"] = [
        t for t in st.session_state["chat_threads"] if t != thread_id
    ]
    if st.session_state.get("pending_hitl", {}) and st.session_state["pending_hitl"].get("thread_id") == thread_id:
        st.session_state["pending_hitl"] = None

    if st.session_state.get("thread_id") == thread_id:
        if st.session_state["chat_threads"]:
            next_tid = st.session_state["chat_threads"][-1]
            st.session_state["thread_id"] = next_tid
            st.session_state["message_history"] = load_conversation(next_tid)
            sync_pending_interrupt(next_tid)
        else:
            reset_chat()


def load_conversation(thread_id: str) -> list[dict]:
    """Load clean UI chat history from the SQLite LangGraph checkpointer."""
    try:
        state = workflow.get_state(config={"configurable": {"thread_id": thread_id}})
        return state.values.get("chat_history", []) if state and state.values else []
    except Exception:
        return []


def get_thread_label(thread_id: str) -> str:
    """Use the first user query as sidebar label, falling back to short thread ID."""
    history = load_conversation(thread_id)
    for msg in history:
        if msg.get("role") == "user" and msg.get("content"):
            text = msg["content"].strip()
            return f"💬 {text[:28]}…" if len(text) > 28 else f"💬 {text}"
    return f"💬 {thread_id[:8]}…"


# ========================= HITL Helpers =========================

def get_pending_interrupt(thread_id: str):
    """Return the first unresolved LangGraph Interrupt for a thread, or None."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state_snapshot = workflow.get_state(config)
        direct_interrupts = getattr(state_snapshot, "interrupts", ()) or ()
        if direct_interrupts:
            return direct_interrupts[0]

        tasks = getattr(state_snapshot, "tasks", ()) or ()
        for task in tasks:
            task_interrupts = getattr(task, "interrupts", ()) or ()
            if task_interrupts:
                return task_interrupts[0]
    except Exception:
        return None
    return None


def sync_pending_interrupt(thread_id: str) -> None:
    """Keep Streamlit pending_hitl state aligned with the SQLite checkpoint."""
    pending = get_pending_interrupt(thread_id)
    if pending is not None:
        value = pending.value if isinstance(pending.value, dict) else {"prompt": str(pending.value)}
        st.session_state["pending_hitl"] = {
            "thread_id": thread_id,
            "data": value,
        }
    else:
        current_pending = st.session_state.get("pending_hitl")
        if current_pending is not None and current_pending.get("thread_id") == thread_id:
            st.session_state["pending_hitl"] = None


# ========================= Graph Execution =========================

NODE_LABELS = {
    "analyse_user_query": "🧠 Analyzing query & classifying intent...",
    "retriever": "🔍 Searching enterprise knowledge base...",
    "resolver": "⚙️ Reasoning over context & planning tools...",
    "tools": "🔧 Executing external tools...",
    "format_response": "📄 Structuring response & citations...",
    "hallucination_check_node": "🛡️ Verifying faithfulness (LLM-as-a-Judge)...",
    "handle_out_of_scope": "🚫 Checking scope...",
    "handle_error": "⚠️ Handling workflow error...",
}


def _stream_markdown(text: str):
    """Yield word+whitespace chunks so Markdown formatting streams smoothly."""
    for token in re.findall(r"\S+\s*", text):
        yield token
        time.sleep(0.012)


def run_graph_with_status(
    input_payload,
    thread_id: str,
    status_title: str = "🚀 Running Incedo Enterprise Workflow...",
    expanded: bool = True,
    stream_final: bool = True,
) -> None:
    """Stream node-level progress into st.status, then stream only the final verified response."""
    config = {"configurable": {"thread_id": thread_id}}
    prev_len = len(st.session_state.get("message_history", []))
    try:
        with st.status(status_title, expanded=expanded) as status:
            for update in workflow.stream(input_payload, config=config, stream_mode="updates"):
                for node_name in update.keys():
                    if node_name in NODE_LABELS:
                        label = NODE_LABELS[node_name]
                        status.update(label=label, state="running")
                        status.write(label)
            status.update(label="✅ Done", state="complete", expanded=False)

        updated_history = load_conversation(thread_id)
        if updated_history:
            add_thread(thread_id)
        if stream_final and len(updated_history) > prev_len:
            latest = updated_history[-1]
            if latest.get("role") == "assistant" and latest.get("content"):
                with st.chat_message("assistant"):
                    st.write_stream(_stream_markdown(latest["content"]))

        st.session_state["message_history"] = updated_history
        sync_pending_interrupt(thread_id)
        st.rerun()
    except Exception as error:
        st.error(f"Workflow execution failed: {error}")


# ========================= Page Configuration & Styling =========================

st.set_page_config(
    page_title="Incedo Enterprise Assistant",
)

CUSTOM_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: linear-gradient(160deg, #09090b 0%, #101013 55%, #0c0c0f 100%) fixed !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"],
.stChatFloatingInputContainer {
    background: #0c0c0f !important;
}
section[data-testid="stSidebar"] {
    background: rgba(12, 12, 15, 0.98) !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}
[data-testid="stSidebarContent"] .stButton > button {
    width: 100%;
    text-align: left;
    border: 1px solid rgba(255,255,255,0.05) !important;
    background: rgba(255,255,255,0.02) !important;
    color: #8b8fa3 !important;
    border-radius: 10px !important;
    padding: 0.55rem 0.65rem !important;
    font-size: 0.84rem;
    transition: all 0.25s ease;
}
[data-testid="stSidebarContent"] .stButton > button:hover {
    background: rgba(255,255,255,0.06) !important;
    border-color: rgba(124,58,237,0.2) !important;
    color: #e0e0e8 !important;
}
[data-testid="stSidebarContent"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #7c3aed, #3b82f6) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    text-align: center !important;
    margin-bottom: 0.8rem !important;
}
[data-testid="stSidebarContent"] [data-testid="stHorizontalBlock"] > div:nth-child(2) button,
[class*="st-key-del_"] button {
    background-color: #dc2626 !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23d1d5db'%3E%3Cpath d='M9 3v1H4v2h16V4h-5V3H9zm-3 5v11a2 2 0 0 0 2 2h8a2 2 0 0 0 2-2V8H6z'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: center !important;
    background-size: 17px 17px !important;
    border: 1px solid rgba(239, 68, 68, 0.5) !important;
    padding: 0.55rem 0 !important;
    min-height: 2.4rem !important;
}
[data-testid="stSidebarContent"] [data-testid="stHorizontalBlock"] > div:nth-child(2) button:hover,
[class*="st-key-del_"] button:hover {
    background-color: #ef4444 !important;
    border-color: #fca5a5 !important;
}
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1px solid rgba(255,255,255,0.04);
    border-radius: 14px !important;
    padding: 1rem 1.25rem !important;
}
h1 {
    background: linear-gradient(135deg, #e8e8f0 20%, #7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 700 !important;
    font-size: 1.75rem !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.title("Incedo Enterprise Assistant (Non Official)")
st.caption("Agentic RAG + External Tools + Faithfulness Judge + Human-in-the-Loop")


# ========================= Session Initialization =========================

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = [t for t in get_all_threads() if load_conversation(t)]

if "message_history" not in st.session_state:
    st.session_state["message_history"] = load_conversation(st.session_state["thread_id"])

if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

sync_pending_interrupt(st.session_state["thread_id"])


# ========================= Sidebar Thread Switcher =========================

st.sidebar.title("Conversations")

if st.sidebar.button("➕ New Chat", type="primary"):
    reset_chat()
    st.rerun()

for tid in st.session_state["chat_threads"][::-1]:
    col_chat, col_del = st.sidebar.columns([5, 1], vertical_alignment="center")
    with col_chat:
        if st.button(get_thread_label(tid), key=f"thread_{tid}", use_container_width=True):
            st.session_state["thread_id"] = tid
            st.session_state["message_history"] = load_conversation(tid)
            sync_pending_interrupt(tid)
            st.rerun()
    with col_del:
        if st.button("\u00A0", key=f"del_{tid}", help="Delete conversation", use_container_width=True):
            delete_conversation(tid)
            st.rerun()


# ========================= Main Chat History =========================

for message in st.session_state["message_history"]:
    role = message.get("role", "assistant")

    if role == "user":
        with st.chat_message("user"):
            st.markdown(message.get("content", ""))

    elif role == "feedback":
        with st.chat_message("user"):
            st.markdown(f"🔄 **Feedback:** {message.get('content', '')}")

    else:
        with st.chat_message("assistant"):
            if message.get("low_confidence"):
                st.warning("⚠️ Low faithfulness score after automatic retries — please review carefully.")

            st.markdown(message.get("content", ""))

            citations = message.get("citations") or []
            tools_used = message.get("tools_used") or []
            faithfulness = message.get("faithfulness_score")

            if citations:
                st.markdown("**📚 Sources**")
                for idx, c in enumerate(citations, start=1):
                    src_name = format_source_path(c.get("source", "Unknown"))
                    cat = c.get("category") or "general"
                    chunk_idx = c.get("chunk_index")
                    chunk_label = f"Chunk {chunk_idx}" if chunk_idx is not None else "Chunk N/A"
                    snippet = c.get("snippet", "")
                    with st.expander(f"{idx}. {src_name} — {chunk_label} ({cat})"):
                        if snippet:
                            st.markdown(f"> {snippet}")
                        else:
                            st.caption("No excerpt available.")

            if faithfulness is not None or tools_used:
                with st.expander("📊 Faithfulness & Tools Used"):
                    if faithfulness is not None:
                        st.markdown(f"**Faithfulness Score:** `{faithfulness:.2f}`")
                    if tools_used:
                        st.markdown(f"**Tools Used:** `{', '.join(tools_used)}`")


# ========================= HITL Approval Controls =========================

pending_hitl = st.session_state.get("pending_hitl")
current_thread_has_pending_hitl = (
    pending_hitl is not None
    and pending_hitl.get("thread_id") == st.session_state["thread_id"]
)

if current_thread_has_pending_hitl:
    data = pending_hitl.get("data", {})
    score = data.get("faithfulness_score")
    score_txt = f" (Faithfulness Score: **{score:.2f}**)" if score is not None else ""

    st.info(
        f"🧑 **Human Review Required**{score_txt}\n\n"
        "Review the response above. Approve it to finalize, or provide feedback to refine retrieval and regenerate."
    )

    feedback_text = st.text_input(
        "Feedback (required if requesting revision)",
        key=f"fb_input_{st.session_state['thread_id']}",
        placeholder="e.g., Focus specifically on supplier onboarding steps or check casual leave carry-forward...",
    )

    action_to_run = None
    col_approve, col_revise = st.columns(2)
    with col_approve:
        if st.button(
            "✅ Approve Response",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True,
        ):
            action_to_run = ("approve", None)

    with col_revise:
        if st.button(
            "🔄 Send Feedback & Refine",
            key=f"revise_{st.session_state['thread_id']}",
            use_container_width=True,
        ):
            if not feedback_text.strip():
                st.warning("Please enter feedback explaining what should be improved.")
            else:
                action_to_run = ("revise", feedback_text.strip())

    # Execute outside st.columns(2) so status and streaming render full-width
    if action_to_run:
        action, fb = action_to_run
        if action == "approve":
            run_graph_with_status(
                Command(resume={"approved": True}),
                st.session_state["thread_id"],
                status_title="🚀 Finalizing approved response...",
                expanded=False,
                stream_final=False,
            )
        else:
            with st.chat_message("user"):
                st.markdown(f"🔄 **Feedback:** {fb}")
            run_graph_with_status(
                Command(resume={"approved": False, "feedback": fb}),
                st.session_state["thread_id"],
            )


# ========================= Chat Input =========================

user_input = st.chat_input(
    "Ask about Incedo HR policies, products, or services...",
    disabled=current_thread_has_pending_hitl,
)

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    run_graph_with_status(
        {"query": user_input},
        st.session_state["thread_id"],
    )
