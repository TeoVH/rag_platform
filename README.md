# 🔍 Plataforma Comparativa: LLM con RAG vs sin RAG

Aplicación educativa en **Streamlit** que compara, lado a lado, las respuestas del modelo **Llama 3.3 70B** (servido vía **Groq API**) cuando se le aplica **Retrieval-Augmented Generation (RAG)** frente a cuando responde usando sólo su conocimiento paramétrico.

## ✨ Qué demuestra la plataforma

| Componente | Implementación |
|---|---|
| **LLM** | `llama-3.3-70b-versatile` en Groq |
| **Tokenizer** | `tiktoken` (cl100k_base como aproximación BPE) con visualización interactiva |
| **Chunking** | 3 estrategias: por caracteres, por tokens, por oraciones — con overlap configurable |
| **Embeddings** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (multilingüe, ideal para español) |
| **Vector store** | FAISS `IndexFlatIP` con embeddings normalizados (similitud coseno) |
| **Contexto visible** | Se muestran los chunks recuperados CON RAG y se explicita la ausencia de contexto SIN RAG |
| **Métricas** | Latencia, tokens de prompt/respuesta, velocidad (tok/s), **groundedness**, similitud entre respuestas |

## 🚀 Cómo ejecutar

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Obtener una API key de Groq (gratis)
Ve a https://console.groq.com/keys y crea una API key.

### 3. Ejecutar
```bash
streamlit run app.py
```

Luego pega tu API key en la barra lateral, carga un documento (o usa el ejemplo incluido sobre EAFIT), y empieza a comparar.

## 🎛️ Cómo usarla

1. **Configura los parámetros RAG** en la barra lateral: estrategia de chunking, tamaño, overlap, top-K.
2. **Carga un documento** (PDF, TXT, texto pegado o el ejemplo incluido) y haz clic en "Procesar documento".
3. **Escribe una pregunta** en la pestaña "Consulta" y haz clic en "Comparar respuestas".
4. La plataforma ejecutará **dos llamadas paralelas al mismo modelo**: una con el contexto recuperado por RAG y otra sin él.
5. Revisa las respuestas, el contexto utilizado, y las métricas.

## 📊 Métricas explicadas

- **Latencia**: tiempo total de la llamada al LLM.
- **Tokens de prompt**: el costo de entrada; RAG infla esta cifra por añadir chunks.
- **Tokens de respuesta**: longitud de la generación.
- **Tokens/segundo**: rendimiento de la API.
- **Groundedness**: similitud coseno promedio entre cada oración de la respuesta y el contexto. Más alto = respuesta más anclada, menos alucinación.
- **Similitud entre respuestas**: cosine similarity entre la respuesta con RAG y la sin RAG. Valores bajos indican que RAG aportó información que el modelo no tenía.

## 💡 Preguntas sugeridas para demostración

Con el documento de ejemplo sobre EAFIT incluido:

- **Responde bien CON y SIN RAG** (conocimiento general): *"¿En qué año se fundó EAFIT?"*
- **Responde bien CON RAG, alucina SIN RAG** (detalle específico): *"¿Cuántos volúmenes tiene la biblioteca?"*
- **Responde bien CON RAG, desactualizado SIN RAG**: *"¿Quién es la rectora actual?"*
- **Fuera de contexto — RAG debe admitirlo**: *"¿Quién ganó el último mundial de fútbol?"*

## 🧩 Estructura

```
rag_platform/
├── app.py              # Aplicación Streamlit completa
├── requirements.txt    # Dependencias
└── README.md           # Este archivo
```

## 🎓 Conceptos pedagógicos cubiertos

- Diferencia entre **conocimiento paramétrico** (pesos del modelo) y **conocimiento contextual** (RAG).
- Por qué el **chunking** afecta la calidad de la recuperación.
- Cómo el **tokenizer** determina el costo y los límites de contexto.
- Cómo medir **fidelidad al contexto** con embeddings.
- Trade-off entre **latencia/costo** (más tokens de entrada) y **precisión** (menos alucinación).
