from pathlib import Path
import uuid
import streamlit as st
from langchain_core.messages import AIMessage
from langgraph.types import Command

from src.agents.graph import workflow, get_all_threads


# ========================= Thread & State Helpers =========================

def generate_thread_id() -> str:
    return str(uuid.uuid4())


def add_thread(thread_id: str) -> None:
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat() -> None:
    st.session_state["thread_id"] = generate_thread_id()
    st.session_state["message_history"] = []
    st.session_state["pending_hitl"] = None
    add_thread(st.session_state["thread_id"])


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


def run_graph_with_status(input_payload, thread_id: str, stream_tokens: bool = True) -> None:
    """Stream node progress and live resolver tokens, then sync SQLite history & HITL."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        if stream_tokens:
            with st.chat_message("assistant"):
                status = st.status("🚀 Running Incedo Enterprise Workflow...", expanded=True)

                def token_generator():
                    for mode, chunk in workflow.stream(
                        input_payload,
                        config=config,
                        stream_mode=["messages", "updates"],
                    ):
                        if mode == "updates":
                            for node_name in chunk.keys():
                                if node_name in NODE_LABELS:
                                    status.update(label=NODE_LABELS[node_name], state="running")
                        elif mode == "messages":
                            msg_chunk, metadata = chunk
                            if (
                                metadata.get("langgraph_node") == "resolver"
                                and isinstance(msg_chunk, AIMessage)
                                and isinstance(msg_chunk.content, str)
                                and msg_chunk.content
                                and not getattr(msg_chunk, "tool_call_chunks", None)
                            ):
                                yield msg_chunk.content

                st.write_stream(token_generator())
                status.update(label="✅ Workflow step complete", state="complete", expanded=False)
        else:
            with st.status("🚀 Finalizing approved response...", expanded=False) as status:
                for _ in workflow.stream(input_payload, config=config, stream_mode="updates"):
                    pass
                status.update(label="✅ Approved", state="complete", expanded=False)

        st.session_state["message_history"] = load_conversation(thread_id)
        sync_pending_interrupt(thread_id)
        st.rerun()
    except Exception as error:
        st.error(f"Workflow execution failed: {error}")


# ========================= Page Configuration & Styling =========================

st.set_page_config(
    page_title="Incedo Enterprise Assistant",
    page_icon="🏢",
)

CUSTOM_CSS = """
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
<style>
html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}
[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #0a0a1a 0%, #111128 50%, #0d0d24 100%);
}
[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stBottomBlockContainer"] {
    background: linear-gradient(to top, rgba(10,10,26,0.97) 70%, transparent) !important;
}
section[data-testid="stSidebar"] {
    background: rgba(10, 10, 28, 0.97) !important;
    border-right: 1px solid rgba(255,255,255,0.05) !important;
}
[data-testid="stSidebarContent"] .stButton > button {
    width: 100%;
    text-align: left;
    border: 1px solid rgba(255,255,255,0.05) !important;
    background: rgba(255,255,255,0.02) !important;
    color: #8b8fa3 !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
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

st.title("🏢 Incedo Enterprise Assistant")
st.caption("Agentic RAG + External Tools + Faithfulness Judge + Human-in-the-Loop")


# ========================= Session Initialization =========================

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = get_all_threads()

if "message_history" not in st.session_state:
    st.session_state["message_history"] = load_conversation(st.session_state["thread_id"])

if "pending_hitl" not in st.session_state:
    st.session_state["pending_hitl"] = None

add_thread(st.session_state["thread_id"])
sync_pending_interrupt(st.session_state["thread_id"])


# ========================= Sidebar Thread Switcher =========================

st.sidebar.title("💬 Conversations")

if st.sidebar.button("➕ New Chat", type="primary"):
    reset_chat()
    st.rerun()

for tid in st.session_state["chat_threads"][::-1]:
    if st.sidebar.button(get_thread_label(tid), key=f"thread_{tid}"):
        st.session_state["thread_id"] = tid
        st.session_state["message_history"] = load_conversation(tid)
        sync_pending_interrupt(tid)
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
                    src_name = Path(c.get("source", "Unknown")).name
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

    col_approve, col_revise = st.columns(2)
    with col_approve:
        if st.button(
            "✅ Approve Response",
            key=f"approve_{st.session_state['thread_id']}",
            type="primary",
            use_container_width=True,
        ):
            run_graph_with_status(
                Command(resume={"approved": True}),
                st.session_state["thread_id"],
                stream_tokens=False,
            )

    with col_revise:
        if st.button(
            "🔄 Send Feedback & Refine",
            key=f"revise_{st.session_state['thread_id']}",
            use_container_width=True,
        ):
            if not feedback_text.strip():
                st.warning("Please enter feedback explaining what should be improved.")
            else:
                run_graph_with_status(
                    Command(resume={"approved": False, "feedback": feedback_text.strip()}),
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
