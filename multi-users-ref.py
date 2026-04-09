"""
멀티유저 멀티세션 RAG 챗봇
- Supabase 기반 회원가입/로그인 (앱 자체 인증)
- 멀티 LLM 지원 (OpenAI · Anthropic · Google Gemini)
- OpenAI Embedding + Supabase Vector DB
- 스트리밍 답변 + 후속 질문 제안

Streamlit Cloud 배포 시:
  Settings → Secrets 에 SUPABASE_URL, SUPABASE_ANON_KEY 등록
"""

import os
import uuid
import hashlib
import secrets
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from supabase import create_client, Client
from openai import OpenAI
import anthropic as anthropic_module
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# ──────────────────── 경로 / 환경 변수 ────────────────────

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent
load_dotenv(PROJECT_ROOT / ".env")

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY", "")

EMBEDDING_MODEL = "text-embedding-3-small"

SYSTEM_PROMPT = (
    "너는 업로드된 문서를 기반으로 질문에 답변하는 RAG 챗봇이야. "
    "답변은 한글 존댓말로 해줘. 문서에서 찾은 내용을 바탕으로 정확하게 답해줘. "
    "모르는 내용은 모른다고 솔직하게 말해줘.\n\n"
    "답변을 완료한 후 반드시 마지막에 아래 형식으로 후속 질문 3개를 제안해줘:\n\n"
    "---\n"
    "📌 **추가 질문 제안**\n"
    "1. (질문1)\n"
    "2. (질문2)\n"
    "3. (질문3)"
)

PROVIDER_MODELS = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o"],
    "Anthropic": ["claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022"],
    "Google Gemini": ["gemini-2.0-flash", "gemini-1.5-pro"],
}

# ──────────────────── Supabase 클라이언트 ────────────────────

supabase: Client | None = (
    create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    if SUPABASE_URL and SUPABASE_ANON_KEY
    else None
)

# ──────────────────── 비밀번호 해싱 ────────────────────


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{hashed}"


def _verify_password(password: str, stored_hash: str) -> bool:
    salt, hashed = stored_hash.split(":", 1)
    return hashlib.sha256((salt + password).encode()).hexdigest() == hashed


# ──────────────────── 회원가입 / 로그인 ────────────────────


def signup(login_id: str, password: str) -> dict | None:
    existing = (
        supabase.table("users")
        .select("id")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        return None
    result = (
        supabase.table("users")
        .insert({"login_id": login_id, "password_hash": _hash_password(password)})
        .execute()
    )
    return result.data[0] if result.data else None


def login(login_id: str, password: str) -> dict | None:
    result = (
        supabase.table("users")
        .select("*")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    user = result.data[0]
    if _verify_password(password, user["password_hash"]):
        return user
    return None


# ──────────────────── 임베딩 ────────────────────


def _openai_client() -> OpenAI | None:
    key = st.session_state.get("openai_api_key", "")
    return OpenAI(api_key=key) if key else None


def get_embedding(text: str) -> list[float]:
    client = _openai_client()
    if not client:
        raise ValueError("OpenAI API 키가 필요합니다.")
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return resp.data[0].embedding


# ──────────────────── PDF 처리 ────────────────────


def process_pdfs(
    uploaded_files, session_id: str, user_id: str
) -> list[str]:
    client = _openai_client()
    if not client:
        raise ValueError("PDF 처리를 위해 OpenAI API 키가 필요합니다.")

    file_names: list[str] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for uploaded_file in uploaded_files:
        file_name = uploaded_file.name
        file_names.append(file_name)

        existing = (
            supabase.table("vector_documents")
            .select("id")
            .eq("file_name", file_name)
            .eq("session_id", session_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if existing.data:
            continue

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name

        try:
            reader = PdfReader(temp_path)
            pages: list[dict] = []
            for idx, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append(
                        {
                            "content": text,
                            "metadata": {"source": file_name, "page": idx + 1},
                        }
                    )
        finally:
            os.unlink(temp_path)

        split_docs: list[dict] = []
        for doc in pages:
            for chunk in splitter.split_text(doc["content"]):
                split_docs.append({"content": chunk, "metadata": doc["metadata"]})

        batch_size = 10
        for i in range(0, len(split_docs), batch_size):
            batch = split_docs[i : i + batch_size]
            texts = [d["content"] for d in batch]
            emb_resp = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)

            rows = []
            for j, emb_data in enumerate(emb_resp.data):
                rows.append(
                    {
                        "content": batch[j]["content"],
                        "metadata": batch[j]["metadata"],
                        "embedding": emb_data.embedding,
                        "file_name": file_name,
                        "session_id": session_id,
                        "user_id": user_id,
                    }
                )
            supabase.table("vector_documents").insert(rows).execute()

    return file_names


# ──────────────────── 벡터 검색 ────────────────────


def search_vectors(
    query: str, session_id: str, user_id: str, k: int = 4
) -> list[dict]:
    query_embedding = get_embedding(query)

    try:
        result = supabase.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_threshold": 0.3,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        return result.data or []
    except Exception:
        result = (
            supabase.table("vector_documents")
            .select("content, metadata, file_name")
            .eq("session_id", session_id)
            .eq("user_id", user_id)
            .limit(k)
            .execute()
        )
        return result.data or []


# ──────────────────── 세션 제목 생성 ────────────────────

_TITLE_INSTRUCTION = (
    "주어진 질문과 답변을 15자 이내의 간결한 한글 제목으로 요약해줘. 제목만 출력해."
)


def generate_session_title(question: str, answer: str) -> str:
    prompt_text = f"질문: {question}\n답변: {answer[:300]}"

    if st.session_state.get("openai_api_key"):
        client = OpenAI(api_key=st.session_state["openai_api_key"])
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": _TITLE_INSTRUCTION},
                {"role": "user", "content": prompt_text},
            ],
            temperature=0.3,
            max_tokens=30,
        )
        return resp.choices[0].message.content.strip()

    if st.session_state.get("anthropic_api_key"):
        client = anthropic_module.Anthropic(
            api_key=st.session_state["anthropic_api_key"]
        )
        resp = client.messages.create(
            model="claude-3-5-haiku-20241022",
            max_tokens=30,
            messages=[
                {"role": "user", "content": f"{_TITLE_INSTRUCTION}\n\n{prompt_text}"}
            ],
        )
        return resp.content[0].text.strip()

    if st.session_state.get("gemini_api_key"):
        genai.configure(api_key=st.session_state["gemini_api_key"])
        model = genai.GenerativeModel("gemini-2.0-flash")
        resp = model.generate_content(f"{_TITLE_INSTRUCTION}\n\n{prompt_text}")
        return resp.text.strip()

    return f"세션_{st.session_state.session_id[:8]}"


# ──────────────────── 세션 관리 ────────────────────


def load_all_sessions(user_id: str) -> list[dict]:
    result = (
        supabase.table("chat_sessions")
        .select("id, session_name, created_at")
        .eq("user_id", user_id)
        .order("created_at", desc=True)
        .execute()
    )
    return result.data or []


def load_session_data(session_id: str, user_id: str) -> dict | None:
    result = (
        supabase.table("chat_sessions")
        .select("*")
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    return result.data[0] if result.data else None


def delete_session_data(session_id: str, user_id: str):
    supabase.table("chat_sessions").delete().eq("id", session_id).eq(
        "user_id", user_id
    ).execute()
    supabase.table("vector_documents").delete().eq("session_id", session_id).eq(
        "user_id", user_id
    ).execute()


def get_vectordb_files(session_id: str, user_id: str) -> list[str]:
    result = (
        supabase.table("vector_documents")
        .select("file_name")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    return list({row["file_name"] for row in result.data}) if result.data else []


# ──────────────────── 스트리밍 채팅 ────────────────────


def stream_chat(messages: list[dict], provider: str, model: str):
    """provider 에 맞는 스트리밍 응답 제너레이터."""

    if provider == "OpenAI":
        client = OpenAI(api_key=st.session_state["openai_api_key"])
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.3,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content if chunk.choices else None
            if token:
                yield token

    elif provider == "Anthropic":
        client = anthropic_module.Anthropic(
            api_key=st.session_state["anthropic_api_key"]
        )
        system_msg = ""
        chat_msgs: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            else:
                chat_msgs.append(m)

        with client.messages.stream(
            model=model,
            max_tokens=4096,
            system=system_msg,
            messages=chat_msgs,
            temperature=0.3,
        ) as stream:
            for text in stream.text_stream:
                yield text

    elif provider == "Google Gemini":
        genai.configure(api_key=st.session_state["gemini_api_key"])

        system_msg = ""
        history: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                system_msg = m["content"]
            elif m["role"] == "assistant":
                history.append({"role": "model", "parts": [m["content"]]})
            else:
                history.append({"role": "user", "parts": [m["content"]]})

        gmodel = genai.GenerativeModel(
            model_name=model,
            system_instruction=system_msg or None,
        )
        last_msg = history.pop()
        chat = gmodel.start_chat(history=history)
        response = chat.send_message(last_msg["parts"][0], stream=True)
        for chunk in response:
            if chunk.text:
                yield chunk.text


# ──────────────────── 세션 상태 초기화 ────────────────────


def init_session_state():
    defaults = {
        "session_id": str(uuid.uuid4()),
        "messages": [],
        "file_names": [],
        "session_saved": False,
        "session_name": "",
        "processed_files": set(),
        "last_selected": "-- 새 세션 --",
        "authenticated": False,
        "user_id": None,
        "user_login_id": None,
        "openai_api_key": "",
        "anthropic_api_key": "",
        "gemini_api_key": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_session():
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.messages = []
    st.session_state.file_names = []
    st.session_state.session_saved = False
    st.session_state.session_name = ""
    st.session_state.processed_files = set()
    st.session_state.last_selected = "-- 새 세션 --"


# ──────────────────── 로그인 / 회원가입 화면 ────────────────────


def show_auth_page():
    st.title("🔐 PDF 기반 멀티유저 멀티세션 RAG 챗봇")
    st.caption("로그인 또는 회원가입을 해주세요.")
    st.markdown("---")

    tab_login, tab_signup = st.tabs(["🔑 로그인", "📝 회원가입"])

    with tab_login:
        with st.form("login_form"):
            login_id = st.text_input("아이디", key="login_id_input")
            password = st.text_input("비밀번호", type="password", key="login_pw_input")
            submitted = st.form_submit_button("로그인", use_container_width=True)

            if submitted:
                if not login_id or not password:
                    st.error("아이디와 비밀번호를 입력해주세요.")
                else:
                    user = login(login_id, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.user_id = user["id"]
                        st.session_state.user_login_id = user["login_id"]
                        st.success(f"✅ 환영합니다, {login_id}님!")
                        st.rerun()
                    else:
                        st.error("❌ 아이디 또는 비밀번호가 올바르지 않습니다.")

    with tab_signup:
        with st.form("signup_form"):
            new_id = st.text_input("아이디", key="signup_id_input")
            new_pw = st.text_input("비밀번호", type="password", key="signup_pw_input")
            new_pw2 = st.text_input(
                "비밀번호 확인", type="password", key="signup_pw2_input"
            )
            submitted = st.form_submit_button("회원가입", use_container_width=True)

            if submitted:
                if not new_id or not new_pw:
                    st.error("아이디와 비밀번호를 입력해주세요.")
                elif new_pw != new_pw2:
                    st.error("비밀번호가 일치하지 않습니다.")
                elif len(new_pw) < 4:
                    st.error("비밀번호는 4자 이상이어야 합니다.")
                else:
                    user = signup(new_id, new_pw)
                    if user:
                        st.success("✅ 회원가입 완료! 로그인 탭에서 로그인해주세요.")
                    else:
                        st.error("❌ 이미 존재하는 아이디입니다.")


# ──────────────────── 메인 앱 ────────────────────


def main():
    st.set_page_config(
        page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇",
        page_icon="📚",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        h1 {color: #1f77b4 !important; font-size: 2.2rem !important;}
        .stButton > button {
            background-color: #1f77b4; color: white; border: none;
            border-radius: 8px; padding: 0.5rem 1.2rem;
            font-size: 0.9rem; font-weight: 600;
        }
        .stButton > button:hover {background-color: #155a8a; color: white;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_session_state()

    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        st.error(
            "⚠️ SUPABASE_URL / SUPABASE_ANON_KEY 환경 변수가 설정되지 않았습니다.\n\n"
            "Streamlit Cloud: Settings → Secrets 에 등록해주세요."
        )
        st.stop()

    # 인증되지 않은 경우 로그인 화면
    if not st.session_state.authenticated:
        show_auth_page()
        return

    # ── 헤더 ──
    st.title("📚 PDF 기반 멀티유저 멀티세션 RAG 챗봇")
    st.caption(
        f"👤 {st.session_state.user_login_id} · "
        "PDF 문서 기반 RAG · Supabase 세션 저장/로드 · 스트리밍 답변"
    )
    st.markdown("---")

    user_id = st.session_state.user_id

    # ━━━━━━━━━━━━ 사이드바 ━━━━━━━━━━━━

    with st.sidebar:
        # ── API 키 입력 ──
        st.header("🔑 API 키 설정")
        st.text_input(
            "OpenAI API Key", type="password", key="openai_api_key"
        )
        st.text_input(
            "Anthropic API Key", type="password", key="anthropic_api_key"
        )
        st.text_input(
            "Google Gemini API Key", type="password", key="gemini_api_key"
        )

        st.markdown("---")

        # ── 세션 관리 ──
        st.header("📂 세션 관리")

        sessions = load_all_sessions(user_id)
        session_map: dict[str, str] = {s["session_name"]: s["id"] for s in sessions}
        options = ["-- 새 세션 --"] + list(session_map.keys())

        selected = st.selectbox("세션 목록", options, key="session_selector")

        if selected != st.session_state.last_selected:
            st.session_state.last_selected = selected
            if selected != "-- 새 세션 --" and selected in session_map:
                data = load_session_data(session_map[selected], user_id)
                if data:
                    st.session_state.session_id = data["id"]
                    st.session_state.messages = data["messages"]
                    st.session_state.file_names = data.get("file_names", [])
                    st.session_state.session_name = data["session_name"]
                    st.session_state.session_saved = True
                    st.session_state.processed_files = set(
                        data.get("file_names", [])
                    )
                    st.rerun()

        # 버튼 1행: 세션저장 / 세션로드
        c1, c2 = st.columns(2)
        with c1:
            save_btn = st.button("💾 세션저장", use_container_width=True)
        with c2:
            load_btn = st.button("📂 세션로드", use_container_width=True)

        # 버튼 2행: 세션삭제 / 화면초기화
        c3, c4 = st.columns(2)
        with c3:
            del_btn = st.button("🗑️ 세션삭제", use_container_width=True)
        with c4:
            clear_btn = st.button("🔄 화면초기화", use_container_width=True)

        # 버튼 3행: VectorDB / 로그아웃
        c5, c6 = st.columns(2)
        with c5:
            vdb_btn = st.button("🗄️ VectorDB", use_container_width=True)
        with c6:
            logout_btn = st.button("🚪 로그아웃", use_container_width=True)

        # ── 버튼 핸들링 ──

        if save_btn:
            if not st.session_state.messages:
                st.warning("저장할 대화가 없습니다.")
            else:
                first_q, first_a = "", ""
                for m in st.session_state.messages:
                    if m["role"] == "user" and not first_q:
                        first_q = m["content"]
                    elif m["role"] == "assistant" and first_q and not first_a:
                        first_a = m["content"]
                        break

                title = (
                    generate_session_title(first_q, first_a)
                    if first_q and first_a
                    else f"세션_{st.session_state.session_id[:8]}"
                )

                try:
                    supabase.table("chat_sessions").upsert(
                        {
                            "id": st.session_state.session_id,
                            "user_id": user_id,
                            "session_name": title,
                            "messages": st.session_state.messages,
                            "file_names": list(st.session_state.file_names),
                        }
                    ).execute()
                    st.session_state.session_saved = True
                    st.session_state.session_name = title
                    st.success(f"✅ 세션 저장 완료: {title}")
                    st.rerun()
                except Exception as e:
                    st.error(f"저장 실패: {e}")

        if load_btn:
            if selected == "-- 새 세션 --":
                st.warning("로드할 세션을 선택해주세요.")
            elif selected in session_map:
                data = load_session_data(session_map[selected], user_id)
                if data:
                    st.session_state.session_id = data["id"]
                    st.session_state.messages = data["messages"]
                    st.session_state.file_names = data.get("file_names", [])
                    st.session_state.session_name = data["session_name"]
                    st.session_state.session_saved = True
                    st.session_state.processed_files = set(
                        data.get("file_names", [])
                    )
                    st.success(f"✅ 세션 로드 완료: {selected}")
                    st.rerun()
                else:
                    st.error("세션 데이터를 찾을 수 없습니다.")

        if del_btn:
            if selected == "-- 새 세션 --":
                st.warning("삭제할 세션을 선택해주세요.")
            elif selected in session_map:
                sid = session_map[selected]
                try:
                    delete_session_data(sid, user_id)
                    if st.session_state.session_id == sid:
                        reset_session()
                    st.success(f"✅ 세션 삭제 완료: {selected}")
                    st.rerun()
                except Exception as e:
                    st.error(f"삭제 실패: {e}")

        if clear_btn:
            reset_session()
            st.rerun()

        if vdb_btn:
            files = get_vectordb_files(st.session_state.session_id, user_id)
            if files:
                st.info("📁 현재 VectorDB 파일 목록:")
                for f in files:
                    st.write(f"  • {f}")
            else:
                st.info("VectorDB에 저장된 파일이 없습니다.")

        if logout_btn:
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

        st.markdown("---")

        # ── 현재 세션 정보 ──
        st.markdown("**현재 세션 정보**")
        st.write(f"📌 {st.session_state.session_name or '새 세션'}")
        st.write(f"💬 대화: {len(st.session_state.messages)}건")
        st.write(f"📄 파일: {len(st.session_state.file_names)}개")

        st.markdown("---")

        # ── 모델 선택 ──
        st.header("⚙️ 모델 설정")

        available_providers: list[str] = []
        if st.session_state.openai_api_key:
            available_providers.append("OpenAI")
        if st.session_state.anthropic_api_key:
            available_providers.append("Anthropic")
        if st.session_state.gemini_api_key:
            available_providers.append("Google Gemini")

        if not available_providers:
            st.warning("채팅을 위해 API 키를 1개 이상 입력해주세요.")
            provider = None
            llm_model = None
        else:
            provider = st.selectbox(
                "LLM 제공자", available_providers, key="llm_provider"
            )
            llm_model = st.selectbox(
                "모델", PROVIDER_MODELS.get(provider, []), key="llm_model"
            )

        st.markdown("---")

        # ── PDF 업로드 ──
        st.header("📄 PDF 업로드")
        if not st.session_state.openai_api_key:
            st.info("📌 PDF 처리를 위해 OpenAI API 키가 필요합니다.")

        uploaded_files = st.file_uploader(
            "PDF 파일을 업로드하세요",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if uploaded_files and st.session_state.openai_api_key:
            new_files = [
                f
                for f in uploaded_files
                if f.name not in st.session_state.processed_files
            ]
            if new_files:
                with st.spinner(f"📄 {len(new_files)}개 파일 처리 중..."):
                    try:
                        names = process_pdfs(
                            new_files, st.session_state.session_id, user_id
                        )
                        existing = set(st.session_state.file_names)
                        for n in names:
                            if n not in existing:
                                st.session_state.file_names.append(n)
                        st.session_state.processed_files.update(
                            f.name for f in new_files
                        )
                        st.success(f"✅ {len(names)}개 파일 처리 완료!")
                    except Exception as e:
                        st.error(f"파일 처리 실패: {e}")

    # ━━━━━━━━━━━━ 메인: 채팅 인터페이스 ━━━━━━━━━━━━

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if user_input := st.chat_input("질문을 입력하세요..."):
        if not available_providers:
            st.error("⚠️ 채팅을 위해 API 키를 입력해주세요.")
            st.stop()

        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # RAG 컨텍스트 검색
        has_vectors = bool(
            st.session_state.file_names or st.session_state.processed_files
        )

        context = ""
        if has_vectors and st.session_state.openai_api_key:
            results = search_vectors(
                user_input, st.session_state.session_id, user_id
            )
            if results:
                parts = []
                for r in results:
                    meta = r.get("metadata") or {}
                    src = meta.get("source", r.get("file_name", "알 수 없음"))
                    pg = meta.get("page", "-")
                    parts.append(f"[출처: {src}, p.{pg}]\n{r['content']}")
                context = "\n\n".join(parts)

        # LLM 메시지 조합
        llm_messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        for m in st.session_state.messages[-11:-1]:
            llm_messages.append({"role": m["role"], "content": m["content"]})

        if context:
            user_prompt = (
                "아래 문서 내용을 참고하여 질문에 답해주세요.\n\n"
                f"[참고 문서]\n{context}\n\n[질문]\n{user_input}"
            )
        else:
            user_prompt = (
                f"[질문]\n{user_input}\n\n"
                "(업로드된 문서가 없으므로 일반 지식으로 답변해주세요.)"
            )

        llm_messages.append({"role": "user", "content": user_prompt})

        cur_provider = st.session_state.get("llm_provider", available_providers[0])
        cur_model = st.session_state.get(
            "llm_model", PROVIDER_MODELS[cur_provider][0]
        )

        # 스트리밍 응답
        with st.chat_message("assistant"):
            placeholder = st.empty()
            full_response = ""

            try:
                for token in stream_chat(llm_messages, cur_provider, cur_model):
                    full_response += token
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
            except Exception as e:
                full_response = f"⚠️ 응답 생성 실패: {e}"
                placeholder.markdown(full_response)

        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )


if __name__ == "__main__":
    main()
