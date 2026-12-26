"""Streamlit interface for TracePrep AI."""
import os
from uuid import uuid4

import streamlit as st

from config import DEFAULT_TOP_K, MAX_CLAIMS, ConfigError
from src.document_loader import DocumentError, load_document
from src.embeddings import get_embeddings
from src.evaluation import build_report
from src.interview_generator import (
    DIFFICULTIES, FOCUS_AREAS, Question, evaluate_answer, generate_questions,
)
from src.llm_utils import LLMError
from src.rag_pipeline import answer_question
from src.resume_analyzer import parse_claims, verify_claim
from src.text_splitter import split_documents
from src.vector_store import VectorStore, VectorStoreError

API_ERRORS = (ConfigError, LLMError, VectorStoreError)
RESULT_KEYS = ("chat", "practice", "claims", "report")
STARTERS = [
    "Summarise my main project.",
    "Which technologies have I used, and where?",
    "What challenges are described in my documents?",
]

STYLE = """
<style>
.block-container { max-width: 1000px; padding-top: 3rem; }
.hero {
    background: #0F172A; border-left: 6px solid #14B8A6;
    padding: 1rem 1.5rem; border-radius: 10px; margin-bottom: 1rem;
}
.hero h1 { color: #FFFFFF; font-size: 2rem; margin: 0; padding: 0; }
.hero p { color: #CBD5E1; margin: 0; }
</style>
"""


def get_store() -> VectorStore:
    """One store per browser session, so visitors cannot see each other's files."""
    st.secrets.load_if_toml_exists()  # makes deployed secrets available
    if "store" not in st.session_state:
        if os.getenv("PERSIST_LOCAL") == "true":
            store = VectorStore(get_embeddings())
        else:
            store = VectorStore(get_embeddings(), path=None, namespace=f"_{uuid4().hex}")
        st.session_state["store"] = store
    return st.session_state["store"]


def clear_results() -> None:
    for key in RESULT_KEYS:
        st.session_state.pop(key, None)


def call(action, *args):
    """Run an AI action with a spinner. Returns None if it fails."""
    try:
        with st.spinner("Thinking..."):
            return action(*args)
    except API_ERRORS as exc:
        st.error(str(exc))
        return None


def show_sources(chunks, labels=None) -> None:
    for number, chunk in enumerate(chunks, start=1):
        label = f"S{number}"
        if labels is None or label in labels:
            with st.expander(f"📎 [{label}] {chunk.metadata['source']}, page {chunk.metadata['page']}"):
                st.text(chunk.page_content)


def documents_tab(store: VectorStore) -> None:
    st.caption("Files are sent to Google Gemini. Don't upload sensitive information.")
    files = st.file_uploader("Upload PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("🚀 Process documents", type="primary", disabled=not files):
        messages = []
        bar = st.progress(0.0)
        for number, file in enumerate(files, start=1):
            bar.progress((number - 1) / len(files), text=f"Processing {file.name}")
            try:
                chunks = split_documents(load_document(file.name, file.getvalue()))
                added = store.add_document(chunks)
                messages.append(("success", f"{file.name}: stored {len(chunks)} chunks.") if added
                                else ("info", f"{file.name}: already processed."))
            except (DocumentError, VectorStoreError) as exc:
                messages.append(("error", f"{file.name}: {exc}"))
        clear_results()
        st.session_state["messages"] = messages
        st.rerun()
    for kind, text in st.session_state.pop("messages", []):
        getattr(st, kind)(text)

    documents = store.list_documents()
    left, right = st.columns(2)
    left.metric("📄 Documents", len(documents), border=True)
    right.metric("🧩 Chunks", store.count(), border=True)
    for doc in documents:
        with st.container(border=True):
            info, action = st.columns([4, 1])
            info.text(f"{doc['source']}: {doc['pages']} page(s), {doc['chunks']} chunks")
            if action.button("🗑️ Delete", key=f"del_{doc['doc_id']}"):
                store.delete_document(doc["doc_id"])
                clear_results()
                st.rerun()


def show_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        show_sources(message.get("chunks", []))


def chat_tab(store: VectorStore, empty: bool) -> None:
    chat = st.session_state.setdefault("chat", [])
    top_k = st.slider("Chunks to retrieve", 1, 10, DEFAULT_TOP_K)
    history = st.container()
    with history:
        for message in chat:
            show_message(message)

    starters = st.empty()
    clicked = None
    if not chat:
        with starters.container():
            for starter in STARTERS:
                if st.button(f"💡 {starter}", disabled=empty):
                    clicked = starter

    question = st.chat_input("Ask about your documents", disabled=empty) or clicked
    if question:
        starters.empty()
        with history:
            show_message({"role": "user", "text": question})
            result = call(answer_question, store, question, top_k)
            if result:
                reply = {"role": "assistant", "text": result[0], "chunks": result[1]}
                show_message(reply)
                chat.extend([{"role": "user", "text": question}, reply])

    if chat and st.button("🧹 Clear chat"):
        st.session_state.pop("chat")
        st.rerun()


def move(step: int) -> None:
    st.session_state["practice"]["index"] += step


def open_follow_up(index: int) -> None:
    """Add the follow-up as a new question (only once) and jump to it."""
    practice = st.session_state["practice"]
    follow_ups = practice.setdefault("follow_ups", {})
    if index not in follow_ups:
        feedback = practice["feedback"][index]
        practice["questions"].append(Question(
            question=feedback.follow_up_question,
            category="Follow-up",
            talking_points="\n\n".join(feedback.missing_or_wrong) or "Explain with a specific example.",
            sources=practice["questions"][index].sources,
        ))
        follow_ups[index] = len(practice["questions"]) - 1
    practice["index"] = follow_ups[index]


def practice_tab(store: VectorStore, empty: bool) -> None:
    first, second, third = st.columns(3)
    difficulty = first.selectbox("Difficulty", DIFFICULTIES)
    focus = second.selectbox("Focus area", FOCUS_AREAS)
    count = third.number_input("Questions", 1, 15, 5)

    if st.button("🎯 Start practice", type="primary", disabled=empty):
        st.session_state.pop("practice", None)
        result = call(generate_questions, store, difficulty, focus, int(count))
        if result and result[0]:
            run_id = st.session_state.get("run_id", 0) + 1
            st.session_state["run_id"] = run_id
            st.session_state["practice"] = {
                "questions": result[0], "chunks": result[1], "index": 0,
                "answers": {}, "feedback": {}, "id": run_id,
            }
        elif result:
            st.warning("No grounded questions were produced. Add more project detail and retry.")

    practice = st.session_state.get("practice")
    if not practice:
        return
    questions, index = practice["questions"], practice["index"]
    item = questions[index]
    done = len(practice["feedback"])
    st.progress(done / len(questions), text=f"Answered {done} of {len(questions)}")
    st.subheader(f"Question {index + 1}: {item.category}")
    st.info(item.question)

    answer = st.text_area("Your answer", value=practice["answers"].get(index, ""),
                          key=f"answer_{practice['id']}_{index}", height=160)
    practice["answers"][index] = answer
    if st.button("✨ Get feedback", disabled=not answer.strip()):
        feedback = call(evaluate_answer, item.question, answer.strip(), practice["chunks"])
        if feedback:
            practice["feedback"][index] = feedback
            if len(practice["feedback"]) == len(questions) and not practice.get("celebrated"):
                practice["celebrated"] = True
                st.session_state["celebrate"] = True
            st.rerun()

    if st.session_state.pop("celebrate", False):
        st.balloons()

    feedback = practice["feedback"].get(index)
    if feedback:
        st.success("**Done well**\n\n" + ("\n".join(f"- {x}" for x in feedback.done_well)
                                          or "Nothing specific yet."))
        st.warning("**Missing or wrong**\n\n" + ("\n".join(f"- {x}" for x in feedback.missing_or_wrong)
                                                 or "No major gaps found."))
        st.markdown(f"**Stronger answer**\n\n{feedback.stronger_answer}")
        st.info(f"Follow-up: {feedback.follow_up_question}")
        st.button("➕ Answer this follow-up", on_click=open_follow_up, args=(index,),
                  key=f"follow_{practice['id']}_{index}")

    with st.expander("💡 Show hints"):
        st.write(item.talking_points)
    show_sources(practice["chunks"], item.sources)

    previous, following = st.columns(2)
    previous.button("⬅️ Previous", on_click=move, args=(-1,), disabled=index == 0)
    following.button("Next ➡️", on_click=move, args=(1,), disabled=index == len(questions) - 1)


def resume_tab(store: VectorStore, empty: bool) -> None:
    claims = parse_claims(st.text_area(f"Resume claims, one per line (max {MAX_CLAIMS})", height=160))
    if len(claims) > MAX_CLAIMS:
        st.warning(f"Only the first {MAX_CLAIMS} claims will be checked.")
    if st.button("🔍 Verify claims", type="primary", disabled=empty or not claims):
        st.session_state.pop("claims", None)
        selected, results = claims[:MAX_CLAIMS], []
        bar = st.progress(0.0)
        for number, claim in enumerate(selected, start=1):
            result = call(verify_claim, store, claim)
            if not result:
                break
            results.append((claim, *result))
            bar.progress(number / len(selected), text=f"Checked {number} of {len(selected)}")
        st.session_state["claims"] = results

    results = st.session_state.get("claims", [])
    if not results:
        return
    statuses = ["Supported", "Partially Supported", "Not Supported"]
    icons = ["✅", "🟡", "❌"]
    for column, status, icon in zip(st.columns(3), statuses, icons):
        total = sum(verdict.status == status for _, verdict, _ in results)
        column.metric(f"{icon} {status}", total, border=True)
    chosen = st.multiselect("Show", statuses, default=statuses)
    for claim, verdict, chunks in results:
        if verdict.status not in chosen:
            continue
        with st.container(border=True):
            st.text(claim)
            show = {"Supported": st.success, "Partially Supported": st.warning}.get(verdict.status, st.error)
            show(verdict.status)
            st.markdown(verdict.reasoning)
            st.caption("Evidence conflicts with this claim." if verdict.contradicted
                       else "No contradiction found. Missing evidence does not make a claim false.")
            show_sources(chunks, verdict.sources)


def readiness_tab(store: VectorStore, empty: bool) -> None:
    st.caption("Based on a sample of up to 30 chunks spread across your documents.")
    if st.button("📊 Generate report", type="primary", disabled=empty):
        st.session_state.pop("report", None)
        result = call(build_report, store)
        if result:
            st.session_state["report"] = result

    report, chunks = st.session_state.get("report", (None, []))
    if not report:
        return
    lines = ["# Interview readiness report"]
    for name, items in report:
        title = name.replace("_", " ").capitalize()
        lines.append(f"\n## {title}\n" + "\n".join(f"- {x}" for x in items))
        with st.expander(title, expanded=name == "demonstrated_strengths"):
            if name == "weekly_plan":
                for day, task in enumerate(items):
                    st.checkbox(task, key=f"plan_{day}_{task}")
            else:
                st.markdown("\n".join(f"- {x}" for x in items) or "None identified.")
    st.download_button("⬇️ Download report", "\n".join(lines), "readiness_report.md")
    st.subheader("Evidence")
    show_sources(chunks)


def main() -> None:
    st.set_page_config(page_title="TracePrep AI", page_icon="🔎", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>🔎 TracePrep AI</h1>'
                '<p>Practise explaining your projects with evidence</p></div>', unsafe_allow_html=True)
    try:
        store = get_store()
    except ConfigError as exc:
        st.error(str(exc))
        st.stop()

    empty = store.count() == 0
    if empty:
        st.info("Start by uploading a file in the Documents tab.")

    docs, ask, prep, resume, readiness = st.tabs(
        ["📁 Documents", "💬 Ask TracePrep", "🎤 Interview Prep", "✅ Resume Verification", "📈 Readiness Analysis"])
    with docs:
        documents_tab(store)
    with ask:
        chat_tab(store, empty)
    with prep:
        practice_tab(store, empty)
    with resume:
        resume_tab(store, empty)
    with readiness:
        readiness_tab(store, empty)


main()