"""
Plataforma comparativa: LLM con RAG vs sin RAG
Modelo: Llama 3.3 70B vía Groq API
Autor: Plataforma educativa para comparación de respuestas
"""

import streamlit as st
import time
import os
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
import tempfile

# LLM / API
from groq import Groq

# Embeddings y vector store
from sentence_transformers import SentenceTransformer
import faiss

# Tokenizer
import tiktoken

# Parsing de documentos
from pypdf import PdfReader

# Métricas
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# CONFIGURACIÓN DE LA PÁGINA
# ============================================================
st.set_page_config(
    page_title="RAG vs No-RAG | Llama 3.3 70B",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS personalizados
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FF6B35 0%, #F7931E 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background: #1a1a2e;
        border-left: 4px solid #FF6B35;
        padding: 1rem;
        border-radius: 6px;
        margin: 0.3rem 0;
    }
    .rag-card {
        background: rgba(76, 175, 80, 0.08);
        border: 1px solid rgba(76, 175, 80, 0.4);
        padding: 1rem;
        border-radius: 8px;
    }
    .norag-card {
        background: rgba(244, 67, 54, 0.08);
        border: 1px solid rgba(244, 67, 54, 0.4);
        padding: 1rem;
        border-radius: 8px;
    }
    .chunk-box {
        background: #0f1419;
        border-left: 3px solid #F7931E;
        padding: 0.6rem 0.8rem;
        margin: 0.4rem 0;
        border-radius: 4px;
        font-size: 0.85rem;
        font-family: 'Courier New', monospace;
    }
    .token-pill {
        display: inline-block;
        background: #2d3748;
        color: #90cdf4;
        padding: 2px 6px;
        margin: 1px;
        border-radius: 3px;
        font-family: monospace;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# INICIALIZACIÓN DE ESTADO
# ============================================================
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embedder" not in st.session_state:
    st.session_state.embedder = None
if "history" not in st.session_state:
    st.session_state.history = []
if "doc_loaded" not in st.session_state:
    st.session_state.doc_loaded = False


# ============================================================
# FUNCIONES DE UTILIDAD
# ============================================================

@st.cache_resource(show_spinner="Cargando modelo de embeddings...")
def load_embedder():
    """Carga el modelo de embeddings (multilingüe, soporta español)."""
    return SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource
def get_tokenizer():
    """Tokenizer compatible para contar tokens (aproximación para Llama)."""
    # cl100k_base es de OpenAI, pero funciona como aproximación razonable
    # para tokens de Llama (el BPE difiere pero es un buen proxy educativo)
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Cuenta tokens usando tiktoken como aproximación."""
    tokenizer = get_tokenizer()
    return len(tokenizer.encode(text))


def tokenize_preview(text: str, max_tokens: int = 30) -> List[str]:
    """Devuelve los primeros N tokens decodificados para visualización."""
    tokenizer = get_tokenizer()
    ids = tokenizer.encode(text)[:max_tokens]
    return [tokenizer.decode([tid]) for tid in ids]


def extract_text_from_pdf(file) -> str:
    """Extrae texto de un PDF."""
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text() or ""
        text += page_text + "\n"
    return text


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    strategy: str = "caracteres"
) -> List[str]:
    """
    Divide el texto en chunks según la estrategia seleccionada.

    Estrategias:
    - 'caracteres': divide por número de caracteres con solapamiento
    - 'tokens': divide por número de tokens
    - 'oraciones': divide por oraciones (aproximado)
    """
    chunks = []

    if strategy == "tokens":
        tokenizer = get_tokenizer()
        token_ids = tokenizer.encode(text)
        step = chunk_size - chunk_overlap
        for i in range(0, len(token_ids), step):
            chunk_ids = token_ids[i:i + chunk_size]
            chunks.append(tokenizer.decode(chunk_ids))
            if i + chunk_size >= len(token_ids):
                break

    elif strategy == "oraciones":
        # División simple por puntos + agrupación
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        current = ""
        for s in sentences:
            if len(current) + len(s) <= chunk_size:
                current += " " + s if current else s
            else:
                if current:
                    chunks.append(current.strip())
                current = s
        if current:
            chunks.append(current.strip())

    else:  # caracteres
        step = chunk_size - chunk_overlap
        for i in range(0, len(text), step):
            chunk = text[i:i + chunk_size]
            if chunk.strip():
                chunks.append(chunk)
            if i + chunk_size >= len(text):
                break

    # Filtramos chunks vacíos o muy cortos
    chunks = [c for c in chunks if len(c.strip()) > 20]
    return chunks


def build_vector_store(chunks: List[str], embedder) -> Tuple[faiss.Index, np.ndarray]:
    """Construye un índice FAISS a partir de los chunks."""
    embeddings = embedder.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype("float32")
    # Normalizamos para usar similitud coseno vía IndexFlatIP
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index, embeddings


def retrieve_chunks(
    query: str,
    index: faiss.Index,
    chunks: List[str],
    embeddings: np.ndarray,
    embedder,
    top_k: int = 3
) -> List[Dict]:
    """Recupera los top-k chunks más relevantes para la consulta."""
    q_emb = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_emb)
    scores, idxs = index.search(q_emb, top_k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        results.append({
            "chunk": chunks[idx],
            "score": float(score),
            "index": int(idx),
        })
    return results


def query_llm(
    client: Groq,
    question: str,
    context: str = None,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.3,
) -> Dict:
    """
    Consulta el LLM con o sin contexto RAG.
    Retorna la respuesta junto con métricas de desempeño.
    """
    if context:
        system_msg = (
            "Eres un asistente experto que responde preguntas usando EXCLUSIVAMENTE "
            "la información proporcionada en el CONTEXTO. Si la respuesta no está en "
            "el contexto, indícalo claramente. Responde en español de forma precisa y concisa."
        )
        user_msg = f"""CONTEXTO:
{context}

PREGUNTA: {question}

Responde basándote únicamente en el contexto anterior."""
    else:
        system_msg = (
            "Eres un asistente útil. Responde la pregunta del usuario usando "
            "únicamente tu conocimiento general. Responde en español de forma precisa."
        )
        user_msg = question

    prompt_tokens_est = count_tokens(system_msg + user_msg)

    start = time.time()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
        max_tokens=800,
    )
    latency = time.time() - start

    answer = response.choices[0].message.content
    usage = response.usage

    return {
        "answer": answer,
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens if usage else prompt_tokens_est,
        "completion_tokens": usage.completion_tokens if usage else count_tokens(answer),
        "total_tokens": usage.total_tokens if usage else (prompt_tokens_est + count_tokens(answer)),
        "tokens_per_sec": (usage.completion_tokens / latency) if (usage and latency > 0) else 0,
        "system_msg": system_msg,
        "user_msg": user_msg,
    }


def semantic_similarity(text_a: str, text_b: str, embedder) -> float:
    """Calcula similitud coseno entre dos textos."""
    embs = embedder.encode([text_a, text_b], convert_to_numpy=True)
    sim = cosine_similarity([embs[0]], [embs[1]])[0][0]
    return float(sim)


def groundedness_score(answer: str, context: str, embedder) -> float:
    """
    Mide qué tan 'anclada' está la respuesta al contexto.
    Divide la respuesta en oraciones y calcula la máxima similitud
    de cada oración con el contexto. Promedia.
    """
    import re
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', answer) if len(s.strip()) > 10]
    if not sentences or not context.strip():
        return 0.0

    context_emb = embedder.encode([context], convert_to_numpy=True)
    sent_embs = embedder.encode(sentences, convert_to_numpy=True)
    sims = cosine_similarity(sent_embs, context_emb).flatten()
    return float(np.mean(sims))


# ============================================================
# INTERFAZ: HEADER
# ============================================================
st.markdown('<div class="main-header">🔍 Comparador LLM: Con RAG vs Sin RAG</div>', unsafe_allow_html=True)
st.caption("**Modelo:** `llama-3.3-70b-versatile` vía Groq  |  **Embeddings:** `paraphrase-multilingual-MiniLM-L12-v2`  |  **Vector DB:** FAISS")

# ============================================================
# SIDEBAR: CONFIGURACIÓN
# ============================================================
with st.sidebar:
    st.header("⚙️ Configuración")

    # API Key
    api_key = st.text_input(
        "🔑 GROQ API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Consigue una gratis en https://console.groq.com/keys"
    )

    st.divider()

    # Parámetros del modelo
    st.subheader("🤖 Parámetros LLM")
    temperature = st.slider("Temperatura", 0.0, 1.0, 0.3, 0.1)

    st.divider()

    # Parámetros RAG
    st.subheader("📚 Parámetros RAG")
    chunk_strategy = st.selectbox(
        "Estrategia de chunking",
        ["caracteres", "tokens", "oraciones"],
        index=0,
        help="Cómo dividir el documento en fragmentos"
    )
    chunk_size = st.slider("Tamaño de chunk", 100, 2000, 500, 50)
    chunk_overlap = st.slider("Solapamiento", 0, 500, 50, 10)
    top_k = st.slider("Top-K chunks a recuperar", 1, 10, 3)

    st.divider()

    # Carga de documento
    st.subheader("📄 Base de conocimiento")
    upload_mode = st.radio(
        "Fuente del documento",
        ["Subir archivo", "Pegar texto", "Ejemplo incluido"]
    )

    doc_text = ""

    if upload_mode == "Subir archivo":
        uploaded = st.file_uploader("PDF o TXT", type=["pdf", "txt"])
        if uploaded is not None:
            if uploaded.name.endswith(".pdf"):
                doc_text = extract_text_from_pdf(uploaded)
            else:
                doc_text = uploaded.read().decode("utf-8", errors="ignore")

    elif upload_mode == "Pegar texto":
        doc_text = st.text_area("Pega tu texto", height=200)

    else:  # Ejemplo
        doc_text = """La Universidad EAFIT fue fundada en 1960 en Medellín, Colombia, inicialmente bajo el nombre Escuela de Administración y Finanzas. En 1971, se agregó el Instituto Tecnológico y pasó a llamarse Escuela de Administración, Finanzas e Instituto Tecnológico (EAFIT).

El campus principal se ubica en el barrio Los Balsos, en El Poblado, y cuenta con más de 12 hectáreas de extensión. Actualmente, EAFIT tiene alrededor de 14,000 estudiantes y ofrece programas de pregrado, maestría, doctorado y educación continua.

La universidad tiene cinco escuelas: Administración, Ciencias Aplicadas e Ingeniería, Economía y Finanzas, Humanidades, y Derecho. La Escuela de Ciencias Aplicadas e Ingeniería ofrece programas en Ingeniería de Sistemas, Ingeniería Mecánica, Ingeniería Civil, Ingeniería de Procesos, Ingeniería de Producción, Ingeniería Matemática, Ingeniería Física, Ingeniería de Diseño de Producto, Ciencia de Datos y Geología.

EAFIT es reconocida por su enfoque en innovación, emprendimiento y vinculación con la industria. Cuenta con acreditación institucional de alta calidad del Ministerio de Educación Nacional de Colombia, y con acreditación internacional AACSB para sus programas de negocios. La biblioteca Luis Echavarría Villegas es considerada una de las mejores bibliotecas universitarias del país, con más de 200,000 volúmenes físicos y acceso a miles de bases de datos digitales.

El rector actual es Claudia Restrepo Montoya, quien asumió el cargo en 2021. Algunos egresados destacados incluyen a Sergio Fajardo (exalcalde de Medellín y exgobernador de Antioquia) y varios líderes empresariales colombianos."""

    if doc_text and st.button("🔨 Procesar documento", type="primary", use_container_width=True):
        with st.spinner("Chunking + embeddings + índice FAISS..."):
            st.session_state.embedder = load_embedder()
            chunks = chunk_text(doc_text, chunk_size, chunk_overlap, chunk_strategy)
            index, embeddings = build_vector_store(chunks, st.session_state.embedder)
            st.session_state.chunks = chunks
            st.session_state.vector_store = (index, embeddings)
            st.session_state.doc_text = doc_text
            st.session_state.doc_loaded = True
        st.success(f"✅ {len(chunks)} chunks procesados")

    if st.session_state.doc_loaded:
        st.info(f"📊 **{len(st.session_state.chunks)}** chunks | **{count_tokens(st.session_state.doc_text):,}** tokens totales")


# ============================================================
# ÁREA PRINCIPAL
# ============================================================
tab_query, tab_chunks, tab_tokenizer, tab_history = st.tabs([
    "🎯 Consulta",
    "📦 Chunks y Embeddings",
    "🔤 Tokenizer",
    "📈 Historial"
])

# -------------------- TAB: CONSULTA --------------------
with tab_query:
    if not api_key:
        st.warning("⚠️ Ingresa tu GROQ API Key en la barra lateral.")
    elif not st.session_state.doc_loaded:
        st.warning("⚠️ Carga y procesa un documento en la barra lateral antes de consultar.")
    else:
        # Ejemplos preconfigurados
        col_q, col_ex = st.columns([3, 1])
        with col_ex:
            example = st.selectbox(
                "Ejemplos rápidos",
                [
                    "—",
                    "¿En qué año se fundó EAFIT?",
                    "¿Quién es la rectora actual?",
                    "¿Qué programas ofrece la escuela de ingeniería?",
                    "¿Cuántos volúmenes tiene la biblioteca?",
                    "¿Quién ganó el último mundial de fútbol?",  # fuera de contexto
                ],
                key="example_select"
            )
        with col_q:
            default_q = example if example != "—" else ""
            question = st.text_input(
                "💬 Escribe tu pregunta",
                value=default_q,
                placeholder="Ej: ¿En qué año se fundó la universidad?"
            )

        if st.button("🚀 Comparar respuestas", type="primary", disabled=not question):
            client = Groq(api_key=api_key)

            # --- Recuperación RAG ---
            with st.spinner("🔎 Recuperando chunks relevantes..."):
                index, embeddings = st.session_state.vector_store
                retrieved = retrieve_chunks(
                    question, index, st.session_state.chunks,
                    embeddings, st.session_state.embedder, top_k
                )
                rag_context = "\n\n---\n\n".join([r["chunk"] for r in retrieved])

            # --- Consulta con RAG ---
            with st.spinner("🤖 Consultando Llama 3.3 70B CON RAG..."):
                try:
                    rag_result = query_llm(client, question, context=rag_context, temperature=temperature)
                except Exception as e:
                    st.error(f"Error en consulta con RAG: {e}")
                    st.stop()

            # --- Consulta sin RAG ---
            with st.spinner("🤖 Consultando Llama 3.3 70B SIN RAG..."):
                try:
                    norag_result = query_llm(client, question, context=None, temperature=temperature)
                except Exception as e:
                    st.error(f"Error en consulta sin RAG: {e}")
                    st.stop()

            # --- Groundedness ---
            ground_rag = groundedness_score(rag_result["answer"], rag_context, st.session_state.embedder)
            ground_norag = groundedness_score(norag_result["answer"], st.session_state.doc_text, st.session_state.embedder)
            sim_answers = semantic_similarity(rag_result["answer"], norag_result["answer"], st.session_state.embedder)

            # Guardamos en historial
            st.session_state.history.append({
                "pregunta": question,
                "lat_rag": rag_result["latency_s"],
                "lat_norag": norag_result["latency_s"],
                "tok_rag": rag_result["total_tokens"],
                "tok_norag": norag_result["total_tokens"],
                "ground_rag": ground_rag,
                "ground_norag": ground_norag,
                "sim": sim_answers,
            })

            # ============ VISUALIZACIÓN DE CONTEXTO ============
            st.markdown("### 📖 Contexto entregado al modelo")
            ctx_col1, ctx_col2 = st.columns(2)

            with ctx_col1:
                st.markdown("**✅ CON RAG — Contexto recuperado**")
                st.markdown(f'<div class="rag-card">', unsafe_allow_html=True)
                st.caption(f"Se recuperaron los top-{top_k} chunks más similares a la pregunta")
                for i, r in enumerate(retrieved, 1):
                    st.markdown(
                        f'<div class="chunk-box"><b>Chunk #{r["index"]}</b> '
                        f'(similitud: <b>{r["score"]:.3f}</b>)<br>{r["chunk"][:400]}{"..." if len(r["chunk"]) > 400 else ""}</div>',
                        unsafe_allow_html=True
                    )
                st.markdown('</div>', unsafe_allow_html=True)

            with ctx_col2:
                st.markdown("**❌ SIN RAG — Sin contexto externo**")
                st.markdown('<div class="norag-card">', unsafe_allow_html=True)
                st.caption("El modelo responde únicamente con su conocimiento preentrenado")
                st.markdown(
                    '<div class="chunk-box">'
                    '<i>⚠️ No se entrega contexto al modelo.<br><br>'
                    'El modelo depende exclusivamente de lo que aprendió durante su entrenamiento. '
                    'Esto puede llevar a alucinaciones, información desactualizada o respuestas genéricas '
                    'cuando la pregunta requiere conocimiento específico del dominio.</i>'
                    '</div>',
                    unsafe_allow_html=True
                )
                st.markdown('</div>', unsafe_allow_html=True)

            # ============ RESPUESTAS ============
            st.markdown("### 💡 Respuestas comparadas")
            ans_col1, ans_col2 = st.columns(2)

            with ans_col1:
                st.markdown("#### ✅ CON RAG")
                st.markdown(f'<div class="rag-card">{rag_result["answer"]}</div>', unsafe_allow_html=True)

            with ans_col2:
                st.markdown("#### ❌ SIN RAG")
                st.markdown(f'<div class="norag-card">{norag_result["answer"]}</div>', unsafe_allow_html=True)

            # ============ MÉTRICAS ============
            st.markdown("### 📊 Métricas de desempeño")

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                delta_lat = rag_result["latency_s"] - norag_result["latency_s"]
                st.metric(
                    "⏱️ Latencia CON RAG",
                    f"{rag_result['latency_s']:.2f}s",
                    delta=f"{delta_lat:+.2f}s vs sin RAG",
                    delta_color="inverse"
                )
            with m2:
                st.metric("⏱️ Latencia SIN RAG", f"{norag_result['latency_s']:.2f}s")
            with m3:
                st.metric(
                    "🎯 Groundedness RAG",
                    f"{ground_rag:.3f}",
                    help="Similitud promedio entre cada oración de la respuesta y el contexto recuperado. Más alto = más anclado."
                )
            with m4:
                st.metric(
                    "🎯 Groundedness sin-RAG",
                    f"{ground_norag:.3f}",
                    help="Similitud de la respuesta sin RAG contra el documento completo."
                )

            m5, m6, m7, m8 = st.columns(4)
            with m5:
                st.metric("🔢 Tokens prompt RAG", f"{rag_result['prompt_tokens']:,}")
            with m6:
                st.metric("🔢 Tokens prompt sin RAG", f"{norag_result['prompt_tokens']:,}")
            with m7:
                st.metric("📝 Tokens respuesta RAG", f"{rag_result['completion_tokens']:,}")
            with m8:
                st.metric("📝 Tokens respuesta sin RAG", f"{norag_result['completion_tokens']:,}")

            m9, m10, m11 = st.columns(3)
            with m9:
                st.metric("⚡ Velocidad RAG (tok/s)", f"{rag_result['tokens_per_sec']:.1f}")
            with m10:
                st.metric("⚡ Velocidad sin-RAG (tok/s)", f"{norag_result['tokens_per_sec']:.1f}")
            with m11:
                st.metric(
                    "🔗 Similitud entre respuestas",
                    f"{sim_answers:.3f}",
                    help="Cosine similarity entre ambas respuestas. Valores cercanos a 1 indican respuestas equivalentes."
                )

            # Interpretación automática
            st.markdown("### 🧠 Interpretación")
            interpretation = []
            if ground_rag > ground_norag + 0.1:
                interpretation.append("✅ **La respuesta con RAG está significativamente más anclada al contexto**, lo que reduce el riesgo de alucinaciones.")
            elif ground_rag < ground_norag:
                interpretation.append("⚠️ La respuesta sin RAG aparece más alineada con el documento — puede ser una pregunta con conocimiento general suficiente.")
            else:
                interpretation.append("ℹ️ Ambas respuestas tienen nivel de anclaje similar.")

            if rag_result["prompt_tokens"] > norag_result["prompt_tokens"] * 2:
                interpretation.append(f"💰 **Costo:** el prompt con RAG consume {rag_result['prompt_tokens']/norag_result['prompt_tokens']:.1f}x más tokens de entrada. Esto es el costo de la recuperación.")

            if sim_answers < 0.5:
                interpretation.append("🔀 **Las respuestas difieren mucho** — probablemente el modelo base no conocía esta información o alucinó.")
            elif sim_answers > 0.85:
                interpretation.append("🟰 **Las respuestas son muy similares** — el conocimiento paramétrico del modelo parece cubrir esta pregunta.")

            for item in interpretation:
                st.markdown(item)


# -------------------- TAB: CHUNKS --------------------
with tab_chunks:
    st.subheader("📦 Inspección de chunks y embeddings")
    if not st.session_state.doc_loaded:
        st.info("Carga un documento para ver los chunks.")
    else:
        chunks = st.session_state.chunks
        _, embeddings = st.session_state.vector_store

        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Total de chunks", len(chunks))
        col_b.metric("Dimensión embeddings", embeddings.shape[1])
        col_c.metric("Tokens promedio por chunk", f"{np.mean([count_tokens(c) for c in chunks]):.0f}")

        st.markdown("#### 📏 Distribución de tamaño de chunks")
        df_chunks = pd.DataFrame({
            "chunk_id": range(len(chunks)),
            "caracteres": [len(c) for c in chunks],
            "tokens": [count_tokens(c) for c in chunks],
        })
        st.bar_chart(df_chunks.set_index("chunk_id")[["tokens"]])

        st.markdown("#### 🔍 Inspeccionar chunk individual")
        idx = st.slider("Seleccionar chunk", 0, len(chunks) - 1, 0)
        st.markdown(f'<div class="chunk-box"><b>Chunk #{idx}</b> ({len(chunks[idx])} chars | {count_tokens(chunks[idx])} tokens)<br><br>{chunks[idx]}</div>', unsafe_allow_html=True)

        with st.expander("🔢 Ver embedding vector (primeros 20 valores)"):
            st.code(str(embeddings[idx][:20].tolist()))


# -------------------- TAB: TOKENIZER --------------------
with tab_tokenizer:
    st.subheader("🔤 Tokenizer en acción")
    st.caption("Usando `cl100k_base` como aproximación educativa para ilustrar tokenización BPE.")

    sample_text = st.text_area(
        "Texto a tokenizar",
        value="La Universidad EAFIT fue fundada en Medellín en 1960.",
        height=100
    )

    if sample_text:
        tokenizer = get_tokenizer()
        token_ids = tokenizer.encode(sample_text)
        tokens = [tokenizer.decode([tid]) for tid in token_ids]

        c1, c2, c3 = st.columns(3)
        c1.metric("Caracteres", len(sample_text))
        c2.metric("Tokens", len(token_ids))
        c3.metric("Ratio char/token", f"{len(sample_text)/max(len(token_ids),1):.2f}")

        st.markdown("#### Tokens visualizados")
        pills_html = " ".join([
            f'<span class="token-pill">{t.replace(" ", "·").replace("<", "&lt;")}</span>'
            for t in tokens
        ])
        st.markdown(pills_html, unsafe_allow_html=True)

        st.markdown("#### IDs de token")
        st.code(str(token_ids))

        st.info(
            "💡 **¿Por qué importa?** El tokenizer define cuántos tokens consume cada prompt. "
            "El pricing de los LLMs y los límites de contexto se miden en tokens, no en palabras. "
            "Palabras en español suelen fragmentarse en 1–3 tokens; números y símbolos también cuentan."
        )


# -------------------- TAB: HISTORIAL --------------------
with tab_history:
    st.subheader("📈 Historial comparativo")
    if not st.session_state.history:
        st.info("Aún no hay consultas registradas.")
    else:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True)

        st.markdown("#### Comparativa visual")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Latencia por consulta (s)**")
            st.line_chart(df[["lat_rag", "lat_norag"]])
        with c2:
            st.markdown("**Tokens consumidos por consulta**")
            st.line_chart(df[["tok_rag", "tok_norag"]])

        st.markdown("**Groundedness comparado**")
        st.bar_chart(df[["ground_rag", "ground_norag"]])

        if st.button("🗑️ Limpiar historial"):
            st.session_state.history = []
            st.rerun()


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "🔧 **Stack:** Streamlit · Groq (Llama 3.3 70B) · FAISS · sentence-transformers · tiktoken · pypdf  |  "
    "**Métricas:** Latencia · Tokens · Groundedness (cosine similarity) · Similitud entre respuestas"
)
