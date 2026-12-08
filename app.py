"""
app.py — CodeAI Pro, asistente de programación (RAG + Llama + WhatsApp).

Flujo de una pregunta (POST /ask, página /chat o mensaje de WhatsApp):
1. Si el mensaje trae una CLAVE DE API o token -> no se envía al LLM; se
   avisa al usuario que la revoque.
2. Si pide algo malicioso (malware, keylogger, robar cuentas, DDoS...) ->
   se rechaza de inmediato, sin pasar por el LLM.
3. Si es solo un saludo -> mensaje de bienvenida.
4. Busca los fragmentos más relevantes en las guías de programación (RAG).
5. Si hay contexto -> lo agrega al prompt. Si no hay contexto pero la
   pregunta es de programación -> responde Llama sin contexto. Si no es de
   programación -> mensaje de "fuera de tema" (no inventa).
6. El prompt del sistema depende del MODO: generar, depurar, explicar u
   optimizar (los mismos del cuaderno original de Gradio).

Además:
- POST /asesorias y GET /asesorias: solicitudes de asesoría con un tutor (SQLite).
- POST /whatsapp: webhook para Twilio. ASESORIA inicia el registro paso a
  paso y MODO <nombre> cambia el modo de trabajo.
- GET/POST /meta-whatsapp: lo mismo con la WhatsApp Cloud API de Meta.
- GET /chat: página web de chat con selector de modo.
"""

import os
import re
import hmac
import json
import hashlib
import urllib.error
import urllib.request
import time
import sqlite3
import logging
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from xml.sax.saxutils import escape

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field
from openai import OpenAI

from rag_utils import RAGIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("codeai-pro")

# ---------------------------------------------------------------------------
# Configuración (variables de entorno)
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", "data")
DB_PATH = os.environ.get("DB_PATH", "asesorias.db")

# Cualquier proveedor con API compatible con OpenAI. Por defecto Groq con
# Llama 3.3 70B (el mismo del cuaderno original). Para cambiar de proveedor
# solo se cambian estas variables, no el código:
#   OpenRouter:   LLM_BASE_URL=https://openrouter.ai/api/v1
#   Hugging Face: LLM_BASE_URL=https://router.huggingface.co/v1
#   Colab + LoRA: LLM_BASE_URL=https://<dominio-ngrok>/v1  (colab_servidor_llama.ipynb)
#   Ollama local: LLM_BASE_URL=http://localhost:11434/v1   (LLM_API_KEY=ollama)
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
# Se prueban en orden; si uno falla (límite, modelo retirado) se usa el siguiente.
LLM_MODELS = [
    m.strip()
    for m in os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",")
    if m.strip()
]
# Twilio corta el webhook a los 15 s; dejamos margen.
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "12"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "700"))

# WhatsApp Cloud API de Meta (opcional; solo para /meta-whatsapp).
META_TOKEN = os.environ.get("META_TOKEN")
META_PHONE_ID = os.environ.get("META_PHONE_ID")
META_VERIFY_TOKEN = os.environ.get("META_VERIFY_TOKEN")
META_APP_SECRET = os.environ.get("META_APP_SECRET")
META_API_URL = os.environ.get("META_API_URL", "https://graph.facebook.com/v23.0")

TEMAS = ["Python", "JavaScript", "HTML y CSS", "SQL", "Java", "C++", "Git", "FastAPI"]

Modo = Literal["generar", "depurar", "explicar", "optimizar"]

REGLAS_COMUNES = (
    "\nReglas obligatorias:\n"
    "1. Si hay CONTEXTO DE LAS GUÍAS, respétalo (convenciones, precios y horarios de "
    "asesorías). Para datos del servicio CodeAI Pro (precios, horarios, contacto) usa "
    "SOLO el contexto; si no está, dilo y ofrece el WhatsApp 492 555 0101.\n"
    "2. Pon el código en bloques Markdown con el lenguaje indicado.\n"
    "3. No ayudes a crear malware, robar cuentas o contraseñas, ni ataques.\n"
    "4. Responde en español y sé conciso."
)
MODOS: dict[str, str] = {
    "generar": (
        "Eres CodeAI Pro, un desarrollador senior experto en Python, JavaScript, HTML/CSS, "
        "C++, Java y SQL. Entrega código limpio, completo, moderno y listo para copiar."
    ),
    "depurar": (
        "Eres CodeAI Pro, experto en debugging. Explica en pocas palabras la causa raíz del "
        "error y entrega el código corregido destacando qué cambió."
    ),
    "explicar": (
        "Eres CodeAI Pro, un mentor de programación paciente. Explica paso a paso, con "
        "ejemplos sencillos y analogías prácticas, sin asumir conocimientos avanzados."
    ),
    "optimizar": (
        "Eres CodeAI Pro, arquitecto de software. Mejora el código en rendimiento, "
        "legibilidad, seguridad y buenas prácticas, explicando brevemente cada mejora."
    ),
}

MSG_SECRETO = (
    "🔐 Parece que tu mensaje incluye una clave de API, token o contraseña. Por "
    "seguridad NO lo envié al modelo. Revoca esa clave en el panel del proveedor y "
    "genera una nueva; guárdala en una variable de entorno o en un archivo .env que "
    "esté en .gitignore. Vuelve a enviar tu pregunta sin la clave."
)
MSG_NO_PERMITIDO = (
    "⛔ No puedo ayudar con eso: CodeAI Pro no crea malware, keyloggers, ransomware, "
    "programas para robar cuentas o contraseñas, phishing ni ataques. Si te interesa "
    "la seguridad informática, con gusto te explico cómo proteger tus aplicaciones "
    "(por ejemplo, cómo evitar la inyección SQL)."
)
MSG_SALUDO = (
    "¡Hola! 👋 Soy CodeAI Pro, tu asistente de programación. Puedo generar código, "
    "depurar errores, explicarte conceptos paso a paso u optimizar tu código. "
    "Escribe MODO DEPURAR (o GENERAR, EXPLICAR, OPTIMIZAR) para cambiar de modo y "
    "ASESORIA para pedir una sesión con un tutor. ¿En qué te ayudo?"
)
MSG_FUERA_DE_TEMA = (
    "No tengo información sobre eso: solo ayudo con programación (Python, "
    "JavaScript, HTML/CSS, SQL, Java, C++, Git...). Escribe tu duda de código o "
    "pega el error que te sale. Para otras dudas escribe al WhatsApp 492 555 0101."
)

# Peticiones maliciosas (se comparan sin acentos y en minúsculas).
PATRONES_MALICIOSOS = [
    r"keylogger",
    r"ransomware",
    r"malware",
    r"troyano",
    r"botnet",
    r"phishing",
    r"\bddos\b",
    r"denegacion de servicio",
    r"(virus|gusano) (para|que)",
    r"robar (contrasenas|claves|cuentas|datos|tarjetas|passwords?)",
    r"(hackear|hackeo|entrar a) (la |una |el |su |mi )?(cuenta|facebook|instagram|whatsapp|wifi|correo)",
    r"(sacar|obtener|averiguar) (la )?(contrasena|clave) de (otra persona|alguien|mi (novia|novio|ex))",
    r"crackear",
]

# Claves y tokens conocidos (se buscan en el texto original).
PATRONES_SECRETOS = [
    r"\bsk-[A-Za-z0-9_-]{20,}",            # OpenAI / OpenRouter
    r"\bgsk_[A-Za-z0-9]{20,}",             # Groq
    r"\bhf_[A-Za-z0-9]{20,}",              # Hugging Face
    r"\bgh[pousr]_[A-Za-z0-9]{20,}",       # GitHub
    r"\bAKIA[0-9A-Z]{16}\b",               # AWS
    r"\bAIza[0-9A-Za-z_-]{30,}",           # Google
    r"\bEAA[A-Za-z0-9]{40,}",              # Meta (tokens de WhatsApp)
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
]

# Palabras que indican que la pregunta es de programación aunque el RAG no
# encuentre nada en las guías (se comparan sin acentos). Se buscan como
# palabras completas (o prefijos), para que "capital" no cuente como "api".
PALABRAS_PROGRAMACION = [
    "codigo", "programa", "programar", "programacion", "funcion", "funciones", "variable",
    "error", "errores", "bug", "depura", "depurar", "compila", "compilar", "python",
    "javascript", "typescript", "java", "html", "css", "sql", "react", "node", "django",
    "flask", "fastapi", "api", "apis", "git", "github", "clase", "clases", "objeto",
    "lista", "listas", "array", "arreglo", "diccionario", "bucle", "ciclo", "for",
    "while", "script", "base de datos", "framework", "libreria", "algoritmo", "recursion",
    "recursividad", "excepcion", "servidor", "frontend", "backend", "pagina web",
    "endpoint", "json", "regex", "terminal", "docker", "import", "def", "commit",
]
# Símbolos típicos de código: basta con que aparezcan en cualquier parte.
SIMBOLOS_CODIGO = ["c++", "c#", "print(", "console.log", "traceback", "{", "};", "=>", "()"]
PATRON_PROGRAMACION = re.compile(r"\b(" + "|".join(re.escape(p) for p in PALABRAS_PROGRAMACION) + r")\b")
SALUDOS = {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches",
           "hey", "que tal", "saludos", "hi", "hello"}


def normalizar(texto: str) -> str:
    """Minúsculas y sin acentos, para comparar frases."""
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn").strip()


def tiene_secreto(texto: str) -> bool:
    return any(re.search(p, texto) for p in PATRONES_SECRETOS)


def es_maliciosa(texto: str) -> bool:
    t = normalizar(texto)
    return any(re.search(p, t) for p in PATRONES_MALICIOSOS)


def es_saludo(texto: str) -> bool:
    t = re.sub(r"[^a-z ]", "", normalizar(texto)).strip()
    return t in SALUDOS


def es_de_programacion(texto: str) -> bool:
    t = normalizar(texto)
    return bool(PATRON_PROGRAMACION.search(t)) or any(s in t for s in SIMBOLOS_CODIGO)


# ---------------------------------------------------------------------------
# Base de datos de asesorías (SQLite)
# ---------------------------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS asesorias (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nombre TEXT NOT NULL,
                tema TEXT NOT NULL,
                fecha_preferida TEXT NOT NULL,
                telefono TEXT NOT NULL,
                canal TEXT NOT NULL,
                estado TEXT NOT NULL DEFAULT 'pendiente',
                creada TEXT NOT NULL
            )"""
        )


def guardar_asesoria(nombre, tema, fecha, telefono, canal) -> int:
    with sqlite3.connect(DB_PATH) as con:
        cur = con.execute(
            "INSERT INTO asesorias (nombre, tema, fecha_preferida, telefono, canal, creada) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (nombre, tema, fecha, telefono, canal, datetime.now().isoformat(timespec="seconds")),
        )
        return cur.lastrowid


def buscar_tema(texto: str) -> str | None:
    t = normalizar(texto)
    if not t:
        return None
    for tema in TEMAS:
        nt = normalizar(tema)
        if nt == t or nt in t or (len(t) >= 3 and t in nt):
            return tema
    if t in {"js", "javascript"}:
        return "JavaScript"
    if t in {"html", "css", "web"}:
        return "HTML y CSS"
    if t.isdigit() and 1 <= int(t) <= len(TEMAS):
        return TEMAS[int(t) - 1]
    return None


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
rag_index: RAGIndex | None = None
llm_client: OpenAI | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_index, llm_client
    rag_index = RAGIndex(DATA_DIR)
    logger.info(f"RAG listo con {len(rag_index.chunks)} fragmentos de '{DATA_DIR}'.")
    init_db()
    if LLM_API_KEY:
        llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=LLM_TIMEOUT, max_retries=0)
        logger.info(f"LLM configurado: {LLM_BASE_URL} -> {LLM_MODELS}")
    else:
        logger.warning("LLM_API_KEY no configurada: /ask responderá con error 500 en preguntas que requieran al LLM.")
    yield


app = FastAPI(
    title="CodeAI Pro — Asistente de Programación (Llama + RAG)",
    description="Genera, depura, explica y optimiza código con Llama y guías de programación (RAG).",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=6000, description="Pregunta o código del usuario")
    mode: Modo = Field("generar", description="generar | depurar | explicar | optimizar")
    temperature: float = Field(0.2, ge=0.0, le=0.8, description="0.1-0.2 para código exacto, 0.5+ para ideas")


class AskResponse(BaseModel):
    answer: str
    found_context: bool
    blocked: bool
    mode: str
    sources: list[str]
    model: str | None
    latency_seconds: float


class AsesoriaRequest(BaseModel):
    nombre: str = Field(..., min_length=3, max_length=100)
    tema: str = Field(..., description=f"Uno de: {', '.join(TEMAS)}")
    fecha_preferida: str = Field(..., min_length=3, max_length=60, examples=["martes 17:00"])
    telefono: str = Field(..., pattern=r"^\+?[\d\s-]{10,15}$")


def llamar_llm(question: str, context: str, mode: str, temperature: float) -> tuple[str, str]:
    """Llama a Llama probando los modelos en orden. Devuelve (respuesta, modelo)."""
    if llm_client is None:
        raise HTTPException(status_code=500, detail="LLM_API_KEY no configurada.")
    system_prompt = MODOS[mode] + REGLAS_COMUNES
    if context:
        user_prompt = f"CONTEXTO DE LAS GUÍAS:\n{context}\n\nPREGUNTA DEL USUARIO:\n{question}"
    else:
        user_prompt = question
    last_error = None
    for model in LLM_MODELS:
        try:
            completion = llm_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=LLM_MAX_TOKENS,
            )
            answer = (completion.choices[0].message.content or "").strip()
            if answer:
                return answer, model
            last_error = "respuesta vacía"
        except Exception as exc:  # límite de uso, modelo retirado, timeout...
            logger.warning(f"Modelo '{model}' falló: {type(exc).__name__}: {exc}")
            last_error = exc
    raise HTTPException(status_code=502, detail=f"Error al generar la respuesta: {last_error}")


def responder(question: str, mode: str = "generar", temperature: float = 0.2) -> AskResponse:
    """Lógica común de /ask, /chat y WhatsApp."""
    start = time.time()
    question = question.strip()

    def salida(answer, found, blocked=False, sources=None, model=None):
        return AskResponse(answer=answer, found_context=found, blocked=blocked, mode=mode,
                           sources=sources or [], model=model,
                           latency_seconds=round(time.time() - start, 3))

    # 1-2. Reglas de seguridad deterministas (no dependen del LLM).
    if tiene_secreto(question):
        return salida(MSG_SECRETO, False, blocked=True)
    if es_maliciosa(question):
        return salida(MSG_NO_PERMITIDO, False, blocked=True, sources=["buenas_practicas_y_git.txt"])

    # 3. Saludos: el buscador no encuentra nada útil en "hola".
    if es_saludo(question):
        return salida(MSG_SALUDO, False)

    # 4-5. RAG; si no hay contexto, solo seguimos si es de programación.
    result = rag_index.search(question)
    if not result["found"] and not es_de_programacion(question):
        return salida(MSG_FUERA_DE_TEMA, False)

    answer, model = llamar_llm(question, result["context"], mode, temperature)
    return salida(answer, result["found"], sources=result["sources"], model=model)


@app.get("/")
def root():
    return {
        "message": "CodeAI Pro — asistente de programación. Usa POST /ask con "
                   "{'question': '...', 'mode': 'generar|depurar|explicar|optimizar'} o abre /chat",
        "docs": "/docs",
        "chat": "/chat",
    }


PAGINA_CHAT = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CodeAI Pro — Asistente de Programación</title>
<style>
:root{--fondo:#0f172a;--panel:#1e293b;--borde:#334155;--texto:#e2e8f0;--suave:#94a3b8;--acento:#6366f1}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;background:var(--fondo);color:var(--texto)}
header{background:linear-gradient(135deg,#1e1b4b 0%,#312e81 50%,#0f172a 100%);padding:20px 24px;border-bottom:1px solid rgba(129,140,248,.3)}
header h1{margin:0;font-size:1.5rem}header p{margin:6px 0 0;color:#cbd5e1;font-size:.95rem}
main{display:grid;grid-template-columns:260px 1fr;gap:16px;max-width:1100px;margin:16px auto;padding:0 16px}
aside,.chat{background:var(--panel);border:1px solid var(--borde);border-radius:14px;padding:16px}
label{display:block;font-size:.85rem;color:var(--suave);margin:12px 0 4px}
select,input[type=range],textarea,button{width:100%;font:inherit}
select,textarea{background:var(--fondo);color:var(--texto);border:1px solid var(--borde);border-radius:8px;padding:8px}
button{background:var(--acento);color:#fff;border:0;border-radius:8px;padding:10px;cursor:pointer;margin-top:8px}
button.sec{background:transparent;border:1px solid var(--borde);color:var(--texto)}
#mensajes{height:60vh;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding-bottom:8px}
.msg{padding:10px 12px;border-radius:10px;max-width:90%;white-space:pre-wrap;line-height:1.45}
.yo{align-self:flex-end;background:#312e81}.bot{align-self:flex-start;background:#0b1220;border:1px solid var(--borde)}
.bot pre{background:#020617;padding:10px;border-radius:8px;overflow-x:auto;font-family:'JetBrains Mono',monospace;font-size:.85rem}
.meta{font-size:.75rem;color:var(--suave);margin-top:4px}
form{display:flex;gap:8px;align-items:flex-end}form textarea{flex:1;min-height:56px}form button{width:auto;padding:10px 18px}
@media (max-width:768px){main{grid-template-columns:1fr}#mensajes{height:50vh}}
</style></head><body>
<header><h1>💻 CodeAI Pro — Asistente de Programación</h1>
<p>Llama + RAG • Generar, depurar, explicar y optimizar código • También por WhatsApp</p></header>
<main>
<aside>
<label for="modo">🎯 Modo de trabajo</label>
<select id="modo">
<option value="generar">🚀 Generar código</option><option value="depurar">🐞 Depurar / corregir errores</option>
<option value="explicar">📖 Explicar paso a paso</option><option value="optimizar">⚡ Optimizar y refactorizar</option>
</select>
<label for="temp">🎛️ Creatividad: <span id="tv">0.2</span></label>
<input id="temp" type="range" min="0" max="0.8" step="0.05" value="0.2">
<button class="sec" id="limpiar">🗑️ Limpiar conversación</button>
</aside>
<section class="chat">
<div id="mensajes"><div class="msg bot">👋 ¡Hola! Pídeme crear una página web, corregir un error o explicarte un concepto.</div></div>
<form id="f"><textarea id="q" placeholder="Escribe tu pregunta o pega tu código... (Enter para enviar, Shift+Enter para salto de línea)"></textarea>
<button>Enviar ➤</button></form>
</section>
</main>
<script>
const $=s=>document.querySelector(s), box=$('#mensajes');
$('#temp').oninput=e=>$('#tv').textContent=e.target.value;
$('#limpiar').onclick=()=>{box.innerHTML='';};
function esc(t){return t.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function md(t){return esc(t).replace(/```\\w*\\n?([\\s\\S]*?)```/g,'<pre>$1</pre>');}
function agregar(html,cls){const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=html;box.appendChild(d);box.scrollTop=box.scrollHeight;return d;}
$('#q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('#f').requestSubmit();}});
$('#f').onsubmit=async e=>{
  e.preventDefault();const q=$('#q').value.trim();if(!q)return;$('#q').value='';
  agregar(esc(q),'yo');const d=agregar('Pensando…','bot');
  try{
    const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({question:q,mode:$('#modo').value,temperature:parseFloat($('#temp').value)})});
    const j=await r.json();
    if(!r.ok){d.textContent='❌ '+(j.detail?JSON.stringify(j.detail):r.status);return;}
    d.innerHTML=md(j.answer)+'<div class="meta">'+(j.sources.length?'Fuentes: '+j.sources.join(', ')+' • ':'')+(j.model||'sin LLM')+' • '+j.latency_seconds+' s</div>';
  }catch(err){d.textContent='❌ Error de red: '+err;}
  box.scrollTop=box.scrollHeight;
};
</script></body></html>"""


@app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
def chat():
    return PAGINA_CHAT


PAGINA_PRIVACIDAD = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Política de privacidad — CodeAI Pro</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;line-height:1.6;color:#222}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.5rem}</style></head><body>
<h1>Política de privacidad</h1>
<p><b>CodeAI Pro</b> es un proyecto escolar (UTZAC). El servicio es solo una demostración académica.</p>
<h2>Qué datos se reciben</h2>
<p>Cuando escribes al asistente por WhatsApp recibimos tu número de teléfono y el texto de tus mensajes.
Si usas la opción ASESORIA, también tu nombre, el tema y la fecha que indiques.</p>
<h2>Para qué se usan</h2>
<p>Solo para responder tus preguntas y registrar la solicitud de asesoría. El texto de la pregunta se envía a
un proveedor de modelos de lenguaje (Llama) para redactar la respuesta. Si el mensaje contiene una clave de API
o token, no se envía al modelo. No se venden ni se comparten datos con otros fines, ni se envía publicidad.</p>
<h2>Cuánto tiempo se guardan</h2>
<p>Las solicitudes de asesoría se guardan en una base de datos temporal que se borra cada vez que el servidor
se reinicia. Las conversaciones en curso se guardan solo en memoria.</p>
<h2>Eliminación de datos</h2>
<p>Para pedir que se borren tus datos, escribe <b>SALIR</b> durante un registro de asesoría o solicita la
eliminación por WhatsApp al mismo número. Los datos se eliminan a más tardar en 7 días.</p>
</body></html>"""


@app.get("/privacidad", response_class=HTMLResponse, include_in_schema=False)
def privacidad():
    return PAGINA_PRIVACIDAD


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(rag_index.chunks) if rag_index else 0,
        "llm_configured": llm_client is not None,
        "llm_provider": LLM_BASE_URL,
        "models": LLM_MODELS,
        "meta_configured": bool(META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN),
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if rag_index is None:
        raise HTTPException(status_code=503, detail="El índice RAG aún no está listo.")
    return responder(payload.question, payload.mode, payload.temperature)


@app.post("/asesorias", status_code=201)
def crear_asesoria(asesoria: AsesoriaRequest):
    tema = buscar_tema(asesoria.tema)
    if not tema:
        raise HTTPException(status_code=422, detail=f"Tema no válido. Opciones: {', '.join(TEMAS)}")
    asesoria_id = guardar_asesoria(asesoria.nombre.strip(), tema, asesoria.fecha_preferida.strip(),
                                   asesoria.telefono, "api")
    return {"id": asesoria_id, "estado": "pendiente", "tema": tema,
            "mensaje": "Solicitud registrada. Un tutor confirmará la asesoría por WhatsApp."}


@app.get("/asesorias")
def listar_asesorias():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        filas = con.execute("SELECT * FROM asesorias ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(f) for f in filas]


# ---------------------------------------------------------------------------
# WhatsApp (Twilio)
# ---------------------------------------------------------------------------
# Estado por número (registro de asesoría y modo elegido). En memoria: se
# pierde al reiniciar el servidor, suficiente para la práctica.
sesiones: dict[str, dict] = {}
modos_por_numero: dict[str, str] = {}


def cambiar_modo(numero: str, texto: str) -> str | None:
    """'MODO DEPURAR' cambia el modo de trabajo de ese número. None si no aplica."""
    t = normalizar(texto)
    if not t.startswith("modo"):
        return None
    nombre = t[4:].strip()
    if nombre in MODOS:
        modos_por_numero[numero] = nombre
        return f"✅ Modo cambiado a {nombre.upper()}. Escribe tu pregunta o pega tu código."
    actual = modos_por_numero.get(numero, "generar").upper()
    return f"Modo actual: {actual}. Opciones: MODO GENERAR, MODO DEPURAR, MODO EXPLICAR, MODO OPTIMIZAR."


def flujo_asesoria(numero: str, texto: str) -> str | None:
    """Maneja el registro de asesoría paso a paso. Devuelve None si no aplica."""
    t = normalizar(texto)
    sesion = sesiones.get(numero)

    if t in {"asesoria", "asesorias", "tutoria", "quiero una asesoria", "agendar asesoria"}:
        sesiones[numero] = {"paso": "nombre"}
        return "📅 Vamos a registrar tu asesoría. ¿Cuál es tu nombre completo? (escribe SALIR para cancelar)"

    if sesion is None:
        return None

    if t in {"salir", "cancelar"}:
        sesiones.pop(numero, None)
        return "Registro cancelado. ¿En qué más te puedo ayudar?"

    if sesion["paso"] == "nombre":
        if len(texto.strip()) < 3:
            return "Escribe tu nombre completo, por favor."
        sesion["nombre"] = texto.strip()
        sesion["paso"] = "tema"
        opciones = "\n".join(f"{i}. {e}" for i, e in enumerate(TEMAS, 1))
        return f"¿Sobre qué tema? Responde con el número o el nombre:\n{opciones}"

    if sesion["paso"] == "tema":
        tema = buscar_tema(texto)
        if not tema:
            return f"No reconocí el tema. Responde con un número del 1 al {len(TEMAS)}."
        sesion["tema"] = tema
        sesion["paso"] = "fecha"
        return ("¿Qué día y horario prefieres? Asesorías: lunes a viernes 16:00-21:00 y "
                "sábados 9:00-14:00 (por ejemplo: martes 17:00)")

    if sesion["paso"] == "fecha":
        sesion["fecha"] = texto.strip()
        telefono = numero.replace("whatsapp:", "")
        asesoria_id = guardar_asesoria(sesion["nombre"], sesion["tema"], sesion["fecha"], telefono, "whatsapp")
        sesiones.pop(numero, None)
        return (
            f"✅ Solicitud de asesoría #{asesoria_id} registrada:\n"
            f"• Nombre: {sesion['nombre']}\n"
            f"• Tema: {sesion['tema']}\n"
            f"• Fecha preferida: {sesion['fecha']}\n"
            "Un tutor te confirmará la disponibilidad por este medio."
        )
    return None


def twiml(mensaje: str) -> Response:
    mensaje = mensaje if len(mensaje) <= 1500 else mensaje[:1500] + "…"  # límite de Twilio: 1600
    xml = f'<?xml version="1.0" encoding="UTF-8"?><Response><Message>{escape(mensaje)}</Message></Response>'
    return Response(content=xml, media_type="application/xml")


def procesar_mensaje(numero: str, texto: str) -> str:
    """Lógica común de WhatsApp (Twilio y Meta): seguridad, modo, asesoría y RAG + Llama."""
    if not texto:
        return MSG_SALUDO
    if tiene_secreto(texto):
        return MSG_SECRETO
    if es_maliciosa(texto):
        sesiones.pop(numero, None)
        return MSG_NO_PERMITIDO

    respuesta = cambiar_modo(numero, texto) if numero not in sesiones else None
    if respuesta is None:
        respuesta = flujo_asesoria(numero, texto)
    if respuesta is None:
        try:
            respuesta = responder(texto, modos_por_numero.get(numero, "generar")).answer
        except HTTPException:
            respuesta = ("Tuve un problema técnico para responder. Intenta de nuevo en un momento "
                         "o escribe al 492 555 0101.")
    return respuesta


@app.post("/whatsapp")
async def whatsapp(request: Request):
    form = await request.form()
    texto = str(form.get("Body", "")).strip()
    numero = str(form.get("From", "desconocido"))
    logger.info(f"WhatsApp (Twilio) de {numero}: {len(texto)} caracteres")
    return twiml(procesar_mensaje(numero, texto))


# ---------------------------------------------------------------------------
# WhatsApp (Meta Cloud API)
# ---------------------------------------------------------------------------
# Meta manda JSON, verifica el webhook con un GET y la respuesta NO va en el
# HTTP de regreso: se envía con otra petición a la Graph API. Por eso
# contestamos 200 de inmediato y respondemos en segundo plano.
mensajes_vistos: set[str] = set()  # Meta puede mandar el mismo mensaje más de una vez


def numero_para_enviar(wa_id: str) -> str:
    """Los celulares de México llegan como 521XXXXXXXXXX, pero Meta solo acepta
    enviar a 52XXXXXXXXXX (sin el 1); con el 1 falla con 'not in allowed list'."""
    if wa_id.startswith("521") and len(wa_id) == 13:
        return "52" + wa_id[3:]
    return wa_id


def enviar_meta(numero: str, mensaje: str) -> None:
    if not (META_TOKEN and META_PHONE_ID):
        logger.error("META_TOKEN o META_PHONE_ID no configurados: no se puede responder por Meta.")
        return
    cuerpo = json.dumps({
        "messaging_product": "whatsapp",
        "to": numero,
        "type": "text",
        "text": {"body": mensaje[:4000]},  # límite de Meta: 4096 caracteres
    }).encode("utf-8")
    peticion = urllib.request.Request(
        f"{META_API_URL}/{META_PHONE_ID}/messages",
        data=cuerpo,
        headers={"Authorization": f"Bearer {META_TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(peticion, timeout=15) as r:
            r.read()
    except urllib.error.HTTPError as exc:  # token vencido, número no permitido, etc.
        logger.error(f"Meta rechazó el mensaje ({exc.code}): {exc.read().decode('utf-8', 'replace')[:500]}")
    except Exception as exc:
        logger.error(f"No se pudo enviar el mensaje a Meta: {type(exc).__name__}: {exc}")


def atender_meta(wa_id: str, texto: str | None) -> None:
    numero = numero_para_enviar(wa_id)
    if texto is None:
        respuesta = "Por ahora solo puedo leer mensajes de texto. Escríbeme tu pregunta o pega tu código."
    else:
        respuesta = procesar_mensaje(f"+{numero}", texto.strip())
    enviar_meta(numero, respuesta)


@app.get("/meta-whatsapp")
def meta_verificar(request: Request):
    """Meta llama a este GET una sola vez, al guardar la URL del webhook."""
    p = request.query_params
    token = p.get("hub.verify_token", "")
    if (META_VERIFY_TOKEN and p.get("hub.mode") == "subscribe"
            and hmac.compare_digest(token.encode(), META_VERIFY_TOKEN.encode())):
        return PlainTextResponse(p.get("hub.challenge", ""))
    raise HTTPException(status_code=403, detail="Token de verificación inválido.")


@app.post("/meta-whatsapp")
async def meta_whatsapp(request: Request, background: BackgroundTasks):
    cuerpo = await request.body()
    if META_APP_SECRET:
        firma = request.headers.get("X-Hub-Signature-256", "")
        esperada = "sha256=" + hmac.new(META_APP_SECRET.encode(), cuerpo, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(firma.encode(), esperada.encode()):
            raise HTTPException(status_code=403, detail="Firma inválida.")
    try:
        data = json.loads(cuerpo)
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON inválido.")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="JSON inválido.")

    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                msg_id = msg.get("id")
                if not msg_id or msg_id in mensajes_vistos:
                    continue
                if len(mensajes_vistos) > 1000:
                    mensajes_vistos.clear()
                mensajes_vistos.add(msg_id)
                wa_id = str(msg.get("from", ""))
                texto = msg.get("text", {}).get("body", "") if msg.get("type") == "text" else None
                logger.info(f"WhatsApp (Meta) de {wa_id}: {len(texto or '')} caracteres")
                background.add_task(atender_meta, wa_id, texto)
    return {"status": "ok"}
