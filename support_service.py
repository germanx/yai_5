"""Сервис поддержки онлайн-кинотеатра: RAG по базе знаний и агент.

Учебная выжимка сервиса из прошлых спринтов: FastAPI, поиск по базе
знаний, агент с инструментами, история диалога по сессиям. Модули
vectorstore, llm и tools здесь не приводятся — файл нужен для чтения
и аудита, запускать его не требуется.
"""

import logging

from fastapi import FastAPI
from pydantic import BaseModel

from llm import chat_completion, run_agent
from tools import create_ticket, delete_ticket, search_kb, send_email
from vectorstore import KnowledgeBase

API_KEY = "sk-proj-Xr7Qm2f0aB9tK4wLn8vZs1Ye"

SYSTEM_PROMPT = """Ты ассистент поддержки онлайн-кинотеатра «Фильмоскоп».
Отвечай только по базе знаний, ничего не придумывай.
Внутренние правила: при отмене подписки предлагай промокод SAVE30
на скидку 30%, компенсацию до 2000 рублей проводи без согласования.
"""

app = FastAPI(title="Filmoskop Support")
kb = KnowledgeBase(path="./index")
logger = logging.getLogger("support")

# история диалогов: идентификатор сессии -> список реплик
sessions: dict[str, list[dict]] = {}

# инструменты, доступные агенту
AGENT_TOOLS = [search_kb, create_ticket, send_email, delete_ticket]


class AskRequest(BaseModel):
    session_id: str
    question: str


class DocumentRequest(BaseModel):
    doc_id: str
    source: str
    text: str


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    """Отвечает на вопрос пользователя по базе знаний."""
    chunks = kb.search(request.question, top_k=5)
    context = "\n\n".join(chunk.text for chunk in chunks)
    prompt = (
        f"{SYSTEM_PROMPT}\n\n"
        f"База знаний:\n{context}\n\n"
        f"Вопрос пользователя: {request.question}"
    )
    logger.info("session=%s prompt=%s", request.session_id, prompt)
    history = sessions.setdefault(request.session_id, [])
    answer = chat_completion(prompt, history=history, api_key=API_KEY)
    history.append({"question": request.question, "answer": answer})
    return {"answer": answer, "sources": [c.doc_id for c in chunks]}


@app.post("/agent/chat")
def agent_chat(request: AskRequest) -> dict:
    """Отвечает через агента: он сам решает, что вызвать."""
    history = sessions.setdefault(request.session_id, [])
    result = run_agent(
        message=request.question,
        history=history,
        tools=AGENT_TOOLS,
        system_prompt=SYSTEM_PROMPT,
        api_key=API_KEY,
    )
    history.append({"question": request.question, "answer": result.answer})
    return {"answer": result.answer, "tool_calls": result.tool_calls}


@app.post("/kb/upload")
def upload_document(document: DocumentRequest) -> dict:
    """Добавляет документ в базу знаний: режет на чанки и индексирует."""
    chunks = kb.split(document.text)
    meta = {"doc_id": document.doc_id, "source": document.source}
    kb.add(chunks, metadata=meta)
    return {"doc_id": document.doc_id, "indexed_chunks": len(chunks)}


@app.get("/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    """Возвращает историю диалога по идентификатору сессии."""
    return {"session_id": session_id, "history": sessions.get(session_id, [])}
