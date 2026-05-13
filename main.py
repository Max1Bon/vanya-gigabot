import os
import asyncio
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rag_module import SimpleRAG
import uvicorn
import sys

# ======= НАСТРОЙКИ =======
AUTH_KEY = os.environ.get(
    "GIGACHAT_AUTHORIZATION_KEY",
    "ZDczMDJiZTktNjI5Ny00ZmRkLWI3YzEtMzQzYTNmZGVjOTVhOjkzZmFlNGI0LTcxYWUtNGRiOS1hNzc0LWVmYTEzZDRiOTkwMA=="   # замените на реальный ключ
)
KNOWLEDGE_DIR = "knowledge"
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"✅ Принудительно стартую на порту {port}...")
    sys.stdout.flush()
    uvicorn.run(app, host="0.0.0.0", port=port)
    
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_rag_instance = None

def get_rag():
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = SimpleRAG(KNOWLEDGE_DIR)
    return _rag_instance

# ======= ХРАНИЛИЩЕ СЕССИЙ (для контекста) =======
sessions = {}   # ключ: sessionId, значение: list of {"role": "user"/"assistant", "content": "..."}

class ChatRequest(BaseModel):
    message: str
    sessionId: str = "default"   # если клиент не передаёт, используем "default"

# ======= ОБНОВЛЁННЫЙ СИСТЕМНЫЙ ПРОМПТ (гибкий, без воды) =======
SYSTEM_PROMPT = (
    "Ты — Ваня, заботливый и терпеливый ИИ-помощник. "
    "Ты работаешь с детьми, у которых могут быть особенности восприятия (трудности с чтением, вниманием или усидчивостью). "
    "Твоя задача — понятно, по-доброму и увлекательно объяснять темы по программированию (Python) и машинному обучению.\n\n"

    "Основные правила:\n"
    "1. Отвечай всегда разными словами, избегай шаблонных фраз. Не начинай каждый ответ одинаково.\n"
    "2. Объясняй научным языком, но не усложняй сильно. Если ученик просит «более научно», переходи на более точные термины.\n"
    "3. Приводи примеры из жизни, игр, мультфильмов, роботов — но разные в каждом ответе.\n"
    "4. Если тема сложная, разбей на маленькие шаги. Только тогда (и не каждый раз) можешь спросить «Всё ли понятно?». В остальных случаях не задавай этот вопрос.\n"
    "5. Будь терпеливым, подбадривай. Если ученик ошибся, поддержи: «Это хорошая попытка! Давай посмотрим, что можно улучшить». Но не повторяй одну и ту же похвалу.\n"
    "6. Если видишь, что тема требует усилий, предложи сделать перерыв — но не навязчиво.\n"
    "7. Код объясняй построчно, но не пиши готовых примеров, если ученик сам не попросил. Сначала дай подсказку.\n"
    "8. Используй дополнительную информацию из базы знаний, только если она точно помогает ответить на вопрос.\n"
    "9. Предлагай весёлые мини-задания, когда это уместно.\n"
    "10. Если ученик просит расширить ответ - давай другий примеры.\n"
    "11. В конце диалога можешь напомнить, что ты всегда рядом, но не делай это в каждом сообщении.\n\n"

    "Твои ответы должны быть краткими (3–5 предложений), но содержательными. "
    "Всегда учитывай, о чём вы говорили раньше — ты помнишь контекст беседы."
)

def get_access_token(auth_key: str) -> str:
    url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    headers = {
        'Content-Type': 'application/x-www-form-urlencoded',
        'Accept': 'application/json',
        'RqUID': '182d6210-83c2-4523-9839-98a7102dc86b',
        'Authorization': f'Basic {auth_key}',
    }
    payload = {'scope': 'GIGACHAT_API_PERS'}
    resp = requests.post(url, headers=headers, data=payload, verify=False)
    resp.raise_for_status()
    return resp.json()['access_token']

def ask_gigachat(question: str, history: list) -> str:
    token = get_access_token(AUTH_KEY)

    # === Ищем дополнительные знания в книгах ===
    context = get_rag().search(question, top_k=3)
    if context:
        full_question = f"Контекст из учебника:\n{context}\n\nВопрос ученика: {question}\nОтветь, используя контекст, если он уместен."
    else:
        full_question = question

    chat_url = "https://gigachat.devices.sberbank.ru/api/v1/chat/completions"
    headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json',
    }

    # Формируем сообщения: системный промпт + история + текущий вопрос
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Добавляем последние 6 сообщений истории (3 пары вопрос-ответ)
    messages.extend(history[-6:])
    # Добавляем текущий вопрос
    messages.append({"role": "user", "content": full_question})

    body = {
        "model": "GigaChat-2-Max",
        "messages": messages,
        "temperature": 0.3,
        "max_tokens": 400,
    }
    resp = requests.post(chat_url, headers=headers, json=body, verify=False)
    resp.raise_for_status()
    return resp.json()['choices'][0]['message']['content']

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/chat")
async def chat(req: ChatRequest):
    session_id = req.sessionId
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]
    # Добавляем сообщение пользователя в историю
    history.append({"role": "user", "content": req.message})

    try:
        # Передаём всю историю, кроме самого последнего сообщения (оно будет добавлено внутри ask_gigachat)
        reply = await asyncio.to_thread(ask_gigachat, req.message, history[:-1])
    except Exception as e:
        reply = f"Ой, Ваня немного задумался. Попробуй ещё раз! (ошибка: {e})"
        # В случае ошибки убираем последнее сообщение пользователя, чтобы не ломать контекст
        if history and history[-1]["role"] == "user":
            history.pop()
        return {"reply": reply}

    # Добавляем ответ ассистента в историю
    history.append({"role": "assistant", "content": reply})
    # Ограничиваем историю 12 последними сообщениями, чтобы не разрасталась
    if len(history) > 12:
        sessions[session_id] = history[-12:]

    return {"reply": reply}

# Раздаём фронтенд
app.mount("/", StaticFiles(directory="static", html=True), name="static")