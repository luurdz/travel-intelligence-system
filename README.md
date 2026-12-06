# Travel Intelligence System

Copiloto de cotización para agencias de viajes. El vendedor escribe el pedido del cliente ("Cusco para 2 en mayo, con upgrade de hotel") y el sistema arma una propuesta con datos tomados solo de los documentos de esa agencia: precio calculado con sus reglas comerciales, itinerario día por día validado, condiciones de pago y cancelación con su fuente, y advertencias para revisar. El vendedor aprueba la propuesta antes de que se envíe al cliente y se registre la reserva con la seña.

Un mismo despliegue atiende a varias agencias. Cada una tiene su API key, su catálogo aislado en Pinecone y sus propias reglas de seña, descuentos y temporada alta.

**Stack:** Python 3.12+ · LangGraph (Supervisor + 3 especialistas, checkpointer en Redis) · RAG híbrido BM25 + Pinecone · FastAPI asíncrona · Redis (cola de jobs y estado) · Pydantic v2 · LangSmith.

## Contenido

- [Problema que resuelve](#problema-que-resuelve)
- [Puesta en marcha](#puesta-en-marcha)
- [Arquitectura](#arquitectura)
- [Grafo de agentes](#grafo-de-agentes)
- [Decisiones técnicas](#decisiones-técnicas)
- [Pantalla web](#pantalla-web)
- [API](#api)
- [Agencias](#agencias)
- [Persistencia](#persistencia)
- [Observabilidad y costos](#observabilidad-y-costos)
- [Escenarios de prueba](#escenarios-de-prueba)
- [Tests](#tests)
- [Evidencia por criterio de la rúbrica](#evidencia-por-criterio-de-la-rúbrica)
- [Configuración](#configuración)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Limitaciones y próximos pasos](#limitaciones-y-próximos-pasos)

## Problema que resuelve

- **El tiempo del vendedor se va en investigar y armar.** En la encuesta de Travel Market Report de 2026 a 722 agentes, investigar es la tarea que más tiempo consume (38%), seguida de armar itinerarios a medida (21%) y comparar proveedores (20%). Cerca del 70% dice que comparar proveedores es lo más difícil de cotizar.
- **Itinerarios imposibles.** Según una encuesta de Goway, el 89% de los agentes recibe clientes con planes hechos con IA, y la queja principal son los itinerarios que ignoran la geografía, los traslados y la logística.
- **Precios que no se pueden inventar.** Los bots de WhatsApp que se venden a agencias en Latinoamérica (Trama, Siete.ai, hellou, Destia) tienen como argumento central que "nunca inventan un precio" y derivan al vendedor. El 83% de las agencias argentinas ya usa IA (OEATUR/FAEVYT 2026).

Este sistema no atiende al cliente: trabaja para el vendedor, en el back-office.

| Problema | Cómo lo resuelve |
|---|---|
| Buscar en muchos documentos | El investigador busca en el catálogo, las tarifas y las políticas de la agencia (RAG híbrido) |
| Precios mal calculados | El precio sale siempre de una tool determinística; el recargo de temporada, el descuento y la seña vienen de la configuración de la agencia, no del modelo |
| Itinerarios imposibles | El planificador solo usa lo que dice el paquete y respeta sus reglas; una validación automática revisa la cantidad de días y que estén todas las excursiones |
| Condiciones mal informadas | La propuesta lista las reglas, pagos y cancelaciones con el archivo de donde salen |
| Enviar o cobrar algo por error | La propuesta se envía y la reserva se registra solo después de que el vendedor la aprueba |
| El cliente vuelve días después | Cada cliente tiene una conversación que sobrevive a reinicios del servidor |
| Saber cuánto cuesta cada cotización | Cada job informa llamadas al LLM, tokens y costo en USD |

Fuentes: [Travel Market Report — Modern Travel Advisor Outlook 2026](https://cdn.travelmarketreport.com/tmr/Outlooks/TMRModernAdvisorOutlook2026/index.html?page=14), [Goway survey](https://aerohaber.com/goway-survey-reveals-what-travel-advisors-really-deal-with/), [Innovación Digital 360](https://www.innovaciondigital360.com/software/erp/el-83-de-las-agencias-de-viajes-argentinas-ya-usa-ia-que-software-esta-transformando-el-turismo-en-2026/), [Travel Weekly — agentic AI](https://www.travelweekly.com/Travel-News/Travel-Agent-Issues/What-agentic-AI-can-do-for-you).

## Puesta en marcha

Requisitos: Python 3.12 o superior, una cuenta de Pinecone (plan gratuito), Redis 8 con los módulos Search y JSON (Redis Cloud gratuito sirve), una API key de Gemini (o de OpenAI/Anthropic) y, opcional, una de LangSmith.

```bash
cp .env.example .env      # completar GOOGLE_API_KEY, PINECONE_API_KEY, REDIS_URL y LANGSMITH_API_KEY
./run.sh
```

`run.sh` es el único comando: crea el venv e instala el proyecto la primera vez, corre `scripts/bootstrap.py` y levanta el worker y la API. Ctrl+C corta los dos. En Windows se corre desde Git Bash.

`scripts/bootstrap.py` es idempotente:

1. Crea el índice serverless de Pinecone si no existe, con la dimensión del modelo de embeddings.
2. Registra en Redis cada agencia de `data/agencies/`.
3. Sube sus documentos a su namespace con ingesta incremental (solo los chunks nuevos o modificados, y borra los que ya no están).
4. Emite una API key para cada agencia que no tenga una y la guarda en `.agency_keys.json`, que no se sube al repo. En Redis queda solo el hash.

```
INFO bootstrap: andes-travel: upserted=0 deleted=0 unchanged=10
INFO bootstrap: rumbo-sur: upserted=0 deleted=0 unchanged=47
Worker corriendo (PID 1234, log en logs/worker.log)
API en http://localhost:8000  ·  documentación en http://localhost:8000/docs
```

La pantalla del copiloto queda en `http://localhost:8000/` y la documentación interactiva (OpenAPI) en `http://localhost:8000/docs`.

## Arquitectura

```mermaid
flowchart LR
    seller([Vendedor / sistema de la agencia]) -->|X-API-Key| api[FastAPI<br/>api/app.py]
    api -->|conversaciones, jobs,<br/>cola LPUSH| redis[(Redis<br/>estado + cola + checkpoints)]
    worker[Worker asyncio<br/>jobs/worker.py] -->|BLMOVE| redis
    worker --> agents[Grafo LangGraph<br/>Supervisor + especialistas]
    agents -->|checkpoint por turno| redis
    agents -->|búsqueda híbrida| rag[RAG por agencia<br/>BM25 + Pinecone]
    rag --> pinecone[(Pinecone<br/>un namespace por agencia)]
    agents --> llm[LLM<br/>Gemini / OpenAI / Anthropic]
    agents -. trazas .-> langsmith[LangSmith]
    api -->|historial| redis
```

- **La API nunca llama al LLM.** `POST /v1/conversations/{id}/messages` guarda el job como `PENDING`, lo encola y responde `202` con el `job_id`. El vendedor consulta el estado con `GET /v1/jobs/{job_id}`.
- **El worker** toma jobs de la cola con hasta `MAX_CONCURRENT_JOBS` en paralelo (semáforo de asyncio) y un solo rate limiter compartido para el LLM. Cómo se comporta ante caídas está en [Persistencia](#persistencia).
- **El grafo** recibe por *runtime context* (no por el estado) la agencia y su RAG: el checkpoint guarda solo datos de la conversación, y el mismo grafo compilado sirve a todas las agencias.
- **Todo es asíncrono**: FastAPI, `redis.asyncio`, el checkpointer `AsyncRedisSaver`, el cliente `AsyncPinecone`, `aembed_query` y `ainvoke` en todos los nodos y tools. No hay llamadas síncronas a servicios externos dentro de funciones `async`.

## Grafo de agentes

Generado con `build_quote_graph(...).get_graph().draw_mermaid()` ([docs/quote_graph.mmd](docs/quote_graph.mmd)):

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	start_turn(start_turn)
	supervisor(supervisor)
	researcher(researcher)
	analyst(analyst)
	planner(planner)
	compose(compose)
	approval(approval)
	__end__([<p>__end__</p>]):::last
	__start__ --> start_turn;
	analyst --> supervisor;
	compose -.-> __end__;
	compose -.-> approval;
	planner --> supervisor;
	researcher --> supervisor;
	start_turn --> supervisor;
	supervisor -.-> analyst;
	supervisor -. &nbsp;FINISH&nbsp; .-> compose;
	supervisor -.-> planner;
	supervisor -.-> researcher;
	approval --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

| Nodo | Qué hace | Salida validada con Pydantic |
|---|---|---|
| `start_turn` | Arma el pedido del turno con el contexto de la conversación y limpia lo que hay que recalcular | — |
| `supervisor` | Decide quién trabaja (salida estructurada), corre la validación automática y aplica reglas fijas: orden de los agentes, no cotizar un paquete que no existe, no cerrar con problemas abiertos ni sin itinerario, tope de pasos | `SupervisorDecision` |
| `researcher` | Agente ReAct con la tool `search_documentation` (hasta 4 búsquedas); después una llamada estructurada convierte lo encontrado en una ficha | `ResearchNotes` |
| `analyst` | Agente ReAct con la tool `calculate_quote` | `QuoteInput` → `CostEstimate` |
| `planner` | Salida estructurada del itinerario, solo con los datos de la ficha | `Itinerary` (días consecutivos) |
| `compose` | Arma la propuesta sin LLM: precio, itinerario, condiciones, fuentes y advertencias | `Proposal` |
| `approval` | `interrupt()`: el grafo queda en pausa hasta que el vendedor decide | `ApprovalDecision` |

**Por qué un Supervisor.** El pedido necesita pasos que dependen unos de otros (sin los datos del paquete no hay precio ni itinerario) y una revisión final contra una rúbrica. Un supervisor que coordina y no ejecuta concentra esa lógica en un solo lugar. Cada especialista recibe solo su instrucción y los datos que necesita, sin el historial de los demás.

**Cómo se evita el bucle infinito.** El supervisor tiene un tope de `SUPERVISOR_MAX_STEPS` pasos. Si se alcanza, la propuesta sale igual, con los problemas pendientes como advertencias para el vendedor.

**Validación automática** (`agents/quality.py`): el precio por persona y las noches del cálculo tienen que coincidir con la ficha, el itinerario tiene que tener noches + 1 días y tiene que aparecer cada excursión del paquete. Un problema vuelve al agente que lo tiene que corregir, con el detalle en el feedback.

**Reintentos.** Los nodos que llaman al LLM tienen un `RetryPolicy` (3 intentos, backoff exponencial) solo para errores transitorios: timeouts, errores de red, 429 y 5xx. Un error de validación no se reintenta.

## Decisiones técnicas

| Decisión | Por qué |
|---|---|
| Copiloto para el vendedor, no bot para el cliente | La propuesta pasa por una persona antes de llegar al cliente: el error de un modelo no llega a un pasajero ni genera un cobro |
| El precio lo calcula una tool, con reglas de la agencia | Un LLM no es confiable haciendo cuentas; las tasas (seña, descuento, temporada) son datos comerciales que cada agencia configura en `agency.json` |
| Un namespace de Pinecone por agencia | Aislamiento de datos sin un índice por cliente; dar de alta una agencia no requiere infraestructura nueva |
| El corpus de BM25 se lee de Pinecone (con TTL) | El worker no depende de archivos locales: los documentos de la agencia viven en un solo lugar |
| Búsqueda híbrida BM25 + vectorial con RRF (pesos 0,3 / 0,7) | BM25 encuentra nombres propios y códigos exactos; la búsqueda vectorial, preguntas parafraseadas. Los pesos vienen de la evaluación de la unidad 4 |
| La API encola y el worker ejecuta | Una cotización tarda entre 40 segundos y 4 minutos con el plan gratuito: ningún request HTTP queda esperando al LLM |
| Un solo pedido trabajando por conversación (`409`) | Dos turnos en paralelo sobre el mismo hilo del checkpointer se pisarían. Un mensaje nuevo sobre una propuesta que espera aprobación no da `409`: la deja como borrador y el worker la cierra antes de procesar el pedido nuevo |
| La cola usa `BLMOVE` a una lista de procesamiento | Un mensaje sale de esa lista solo cuando el worker terminó con él: si el worker muere a mitad de un pedido, al arrancar de nuevo lo encuentra |
| La agencia y el RAG van en el *runtime context*, no en el estado | El checkpoint guarda solo datos serializables de la conversación, y el mismo grafo compilado sirve a todas las agencias |
| El serializador del checkpointer tiene una lista blanca de clases | Solo se reconstruyen las clases Pydantic del estado (`agents/schemas.py`), nunca un tipo arbitrario guardado en Redis |
| API keys con hash SHA-256 en Redis | Una filtración de Redis no expone credenciales; emitir una key nueva invalida la anterior |
| `pydantic-settings` para toda la configuración | El sistema no arranca con una variable faltante o inválida, y ningún modelo, índice o URL queda escrito en el código |
| `compose` no usa LLM | La propuesta se arma con datos ya validados: no puede introducir un precio o un lugar nuevo |

## Pantalla web

`http://localhost:8000/` es una página para que el vendedor use el copiloto sin otra herramienta. La sirve la misma API (un solo archivo, `api/static/index.html`, sin build) y usa los mismos endpoints que cualquier integración.

- Se elige la agencia y se ven sus reglas comerciales (seña, descuento por pago contado, recargo de temporada alta).
- Una conversación por cliente, con una referencia opcional, por ejemplo el número de cliente.
- Mientras el copiloto trabaja, la pantalla muestra el estado del pedido y el último paso del supervisor.
- La propuesta se muestra con el desglose del precio, el itinerario, lo que incluye, las condiciones, las fuentes y las advertencias, y los botones **Aprobar y enviar** y **Dejar como borrador**, con una nota opcional.
- Cada respuesta muestra cuánto tardó el copiloto (y, aparte, cuánto esperó la aprobación), las llamadas al LLM, los tokens, el costo estimado en el plan pago y el link a su traza en LangSmith.
- "Ver agentes" muestra los mensajes internos de la conversación (decisiones del supervisor, respuestas del investigador, el analista y el planificador).

**API keys.** En un servidor compartido, cada agencia ingresa su key en la pantalla. Para una demo en la propia máquina, `DEMO_LOCAL_KEYS=true` hace que la pantalla lea las keys de `.agency_keys.json`, solo para pedidos que llegan desde `localhost`. El valor por defecto es `false`.

## API

Todas las rutas `/v1` necesitan el header `X-API-Key` con la key de la agencia. Una agencia no puede ver conversaciones ni jobs de otra (`404`).

| Método | Ruta | Qué hace | Respuestas |
|---|---|---|---|
| GET | `/health` | Estado de Redis, del worker (latido de los últimos 30 s) y del tracing (sin key). `degraded` si Redis o el worker no responden | 200 |
| GET | `/ui/config` | Keys locales de demo y URL de las trazas para la pantalla (sin key) | 200 |
| GET | `/v1/agency` | Agencia de la key y sus reglas comerciales | 200, 401 |
| POST | `/v1/conversations` | Crea una conversación para un cliente (`client_reference` opcional) | 201, 401, 422 |
| GET | `/v1/conversations` | Conversaciones de la agencia, de la más nueva a la más vieja | 200, 401 |
| GET | `/v1/conversations/{id}/jobs` | Un job por pedido, con su propuesta, la decisión del vendedor, el uso y las trazas | 200, 404 |
| GET | `/v1/conversations/{id}` | Historial leído del checkpoint (`?include_agents=true` suma los mensajes internos) | 200, 404 |
| POST | `/v1/conversations/{id}/messages` | Encola un pedido (`text`, de 3 a 2000 caracteres). Si hay una propuesta esperando aprobación, queda como borrador | 202, 404, 409 (hay un pedido trabajando), 422 |
| GET | `/v1/jobs/{job_id}` | Estado, propuesta para aprobar, resultado, error y uso | 200, 404 |
| POST | `/v1/jobs/{job_id}/approval` | Decisión del vendedor (`approved`, `note`) | 202, 404, 409, 422 |

Estados de un job: `PENDING` → `RUNNING` → `WAITING_APPROVAL` (si hay propuesta) → `PENDING` → `RUNNING` → `DONE`, o `FAILED` ante cualquier excepción o si el worker se reinició en el medio (el motivo queda en `error`; el detalle técnico, en el log del worker). Los ids de las rutas tienen que ser UUID (`422` si no).

```bash
KEY=$(python -c "import json; print(json.load(open('.agency_keys.json'))['rumbo-sur'])")
CONV=$(curl -s -X POST localhost:8000/v1/conversations -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"client_reference": "C-1042"}' | python -c "import sys, json; print(json.load(sys.stdin)['conversation_id'])")
curl -s -X POST localhost:8000/v1/conversations/$CONV/messages -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"text": "Cotizá Cusco y Machu Picchu para 2 personas con upgrade de hotel, salida el 10 de mayo"}'
# {"job_id": "...", "conversation_id": "...", "status": "PENDING"}
curl -s localhost:8000/v1/jobs/<job_id> -H "X-API-Key: $KEY"          # repetir hasta WAITING_APPROVAL
curl -s -X POST localhost:8000/v1/jobs/<job_id>/approval -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"approved": true, "note": "Enviar hoy"}'
```

Resultado de un job terminado (escenario 1, resumido):

```json
{
  "status": "DONE",
  "result": {
    "answer": "Cusco y Machu Picchu para 2 pasajero(s), 7 noches.\nTotal: 4390.0 USD (seña 1317.0 USD, saldo 3073.0 USD).\nDía 1: Llegada a Cusco\n...",
    "proposal": {
      "agency_name": "Rumbo Sur Viajes",
      "package_name": "Cusco y Machu Picchu",
      "cost": {"price_per_person": 1950.0, "people": 2, "nights": 7, "extra_per_night": 35.0, "total": 4390.0, "deposit_rate": 0.3, "deposit": 1317.0, "balance": 3073.0},
      "itinerary": [{"day": 1, "title": "Llegada a Cusco", "activities": ["..."]}],
      "conditions": ["Las entradas a Machu Picchu tienen cupo diario, así que la reserva debe confirmarse al menos 45 días antes de la salida.", "Por la altura de Cusco, se recomienda no planificar actividades exigentes el primer día.", "Pagos: ...", "Cancelación: ..."],
      "sources": ["paquetes_y_destinos.md", "politica_de_cancelacion.md"],
      "warnings": []
    },
    "booking_status": "approved",
    "supervisor_steps": 4
  },
  "usage": {"llm_calls": 12, "input_tokens": 19343, "output_tokens": 1809, "cost_usd": 0.010325}
}
```

## Agencias

Cada carpeta de `data/agencies/` es una agencia: un `agency.json` con sus reglas comerciales y sus documentos en Markdown con front matter (`category: paquetes`, `pagos`, `cancelaciones`, ...).

| Agencia | Documentos | Chunks | Seña | Descuento contado | Recargo temporada alta |
|---|---|---|---|---|---|
| `rumbo-sur` (Rumbo Sur Viajes, Buenos Aires) | 8 | 47 | 30% | 5% | 25% |
| `andes-travel` (Andes Travel, Mendoza) | 3 | 10 | 40% | 8% | 20% |

Para sumar una agencia: crear `data/agencies/<id>/agency.json` y sus `.md`, y correr `python scripts/bootstrap.py`. Para emitir keys nuevas: `python scripts/bootstrap.py --rotate-keys`.

## Persistencia

| Clave en Redis | Contenido | Vencimiento |
|---|---|---|
| `tis:agency:{agency_id}` | Perfil de la agencia y hash de su API key | — |
| `tis:apikey:{sha256}` | `agency_id` de esa key | — |
| `tis:agency:{agency_id}:conversations` | Conversaciones de la agencia, ordenadas por fecha | — |
| `tis:conversation:{id}` | Agencia, referencia del cliente y job activo | `JOB_TTL_SECONDS` |
| `tis:conversation:{id}:jobs` | Jobs de la conversación, en orden | `JOB_TTL_SECONDS` |
| `tis:job:{id}` | Estado, pedido, propuesta, decisión y nota del vendedor, resultado, error, uso e ids de trazas | `JOB_TTL_SECONDS` |
| `tis:queue` | Cola de mensajes `run` y `resume` (LPUSH) | — |
| `tis:queue:processing` | Mensajes que el worker está procesando (BLMOVE desde `tis:queue`; salen con el ack) | — |
| `tis:queue:dead` | Mensajes que no pasan la validación de `QueueMessage` | — |
| `tis:worker:heartbeat` | Último latido del worker | 30 s |
| `checkpoint:*`, `checkpoint_write:*` | Checkpoints de LangGraph (`AsyncRedisSaver`), hilo `{agency_id}:{conversation_id}` | `JOB_TTL_SECONDS`, se renueva al leer |

El checkpointer guarda el estado del grafo después de cada nodo. Por eso:

- **La conversación sobrevive a un reinicio.** En el escenario 5 se apagaron la API y el worker entre dos turnos; el segundo turno ("Ahora son 4 pasajeros y pagan el total en efectivo") se cotizó sobre el paquete del primero, con el mismo itinerario, y el historial se leyó del checkpoint.
- **La aprobación puede llegar horas después.** El job queda en `WAITING_APPROVAL` y el grafo se reanuda desde el `interrupt()` con `Command(resume=...)`, aunque el worker se haya reiniciado.
- **Un hilo nunca mezcla agencias.** El `thread_id` incluye el `agency_id`.

`tests/test_persistence.py` lo prueba contra Redis real: abre el checkpointer, deja una conversación esperando aprobación, lo cierra, abre uno nuevo, aprueba y sigue con otro turno.

**Caídas del worker.**

- **Muerte a mitad de un pedido.** El mensaje queda en `tis:queue:processing`. Al arrancar, el worker marca esos jobs como `FAILED` ("Interrumpido por un reinicio del worker") y libera la conversación. No los vuelve a correr solos: el turno pudo haber quedado a medias en el checkpoint, y repetirlo duplicaría el mensaje del vendedor en el historial.
- **Ctrl+C o SIGTERM.** Cancela los jobs en curso y los deja `FAILED` con el mismo motivo.
- **Errores de Redis al leer la cola.** El loop los registra y reintenta con espera creciente, hasta 30 s.
- **Visibilidad.** El worker escribe un latido cada 10 s, y `/health` responde `degraded` si falta.

Se probó en vivo matando el proceso del worker con un pedido en curso:

1. `/health` pasó a `worker: false`.
2. El job quedó en `RUNNING` y un mensaje nuevo daba `409`.
3. Al levantar el worker, el job pasó a `FAILED` y la conversación aceptó el pedido de nuevo.

## Observabilidad y costos

Con `LANGSMITH_TRACING=true`, cada ejecución del grafo es una traza en LangSmith con un span por nodo, por llamada al LLM, por tool y por retriever:

- **Nombre:** `quote-{agency_id}-{job_id[:8]}`.
- **Tags:** `agency:{id}`, `prompt:{PROMPT_VERSION}`, `action:run|resume`.
- **Metadata:** `job_id`, `agency_id`, `conversation_id`, `prompt_version`, `llm_model`.

Así se filtra por agencia, se compara una versión de prompts con otra y se encuentra la traza de un job a partir de su id.

**Tokens y costo por job.** Un `UsageMetadataCallbackHandler` suma los tokens de entrada y salida que el proveedor informa en cada respuesta y cuenta las llamadas al LLM; el worker suma además el tiempo que estuvo ejecutando el grafo (`processing_seconds`). Una reanudación suma al uso anterior.

`cost_usd` es una **estimación**: tokens × la tarifa paga configurada en `LLM_INPUT_PRICE_PER_MTOK` y `LLM_OUTPUT_PRICE_PER_MTOK`. `.env.example` trae la tarifa Standard de `gemini-3.5-flash-lite` (USD 0,30 por millón de tokens de entrada y 2,50 de salida, [página oficial de precios](https://ai.google.dev/gemini-api/docs/pricing), consultada el 26/11/2026). Con esa tarifa, la cotización del escenario 1 (19.343 tokens de entrada y 1.809 de salida) costaría USD 0,0103. En el plan gratuito de Gemini no se cobra; con las dos tarifas en 0 la pantalla muestra "Sin costo (plan gratuito)". La estimación no incluye los embeddings de las búsquedas (USD 0,15 por millón en el plan pago). Los `cost_usd` guardados en [docs/evidence/scenarios.json](docs/evidence/scenarios.json) se calcularon con una tarifa de ejemplo anterior (0,10 / 0,40); los tokens de ese archivo son los reales.

El modelo queda fijado (`gemini-3.5-flash-lite`) y no con el alias `gemini-flash-lite-latest`: Google cambia el modelo de los alias `-latest` con cada versión, y con eso cambian la tarifa y el comportamiento.

**Logs.** El worker registra cada decisión del supervisor (`Step 2 -> analyst: ... | feedback: ...`) y el fin de cada job en `logs/worker.log`.

`python scripts/export_traces.py` exporta las trazas raíz del proyecto a [docs/evidence/langsmith_runs.json](docs/evidence/langsmith_runs.json) (latencia, tokens, tags y metadata de cada ejecución). Capturas del panel de LangSmith (proyecto `travel-intelligence-system`, últimos 14 días):

| Captura | Qué muestra |
|---|---|
| [Lista de trazas](docs/screenshots/01_lista_de_trazas.jpg) | Una traza raíz por ejecución del grafo (`quote-{agencia}-{job}`), con entrada, salida y latencia. Las de entrada `{"goto":[]...}` son reanudaciones después de la aprobación. La que figura como pendiente es el job interrumpido a propósito en la prueba de caída del worker |
| [Árbol de nodos](docs/screenshots/02_arbol_de_nodos.jpg) | El escenario 1: `start_turn` → supervisor → researcher → supervisor → analyst → supervisor → planner → supervisor, con la duración de cada nodo |
| [Tags y metadata](docs/screenshots/03_tags_y_metadata.jpg) | Tags `agency:rumbo-sur`, `action:run`, `prompt:v1` y metadata `agency_id`, `conversation_id`, `job_id`, `llm_model`, `prompt_version` y `thread_id`. Es una traza anterior a fijar el modelo, por eso `llm_model` muestra el alias |
| [Latencia por nodo](docs/screenshots/04_latencia_por_nodo.jpg) | Vista en cascada de la misma traza: el investigador se lleva 109 de los 212 segundos |
| [Tokens, costo y latencia](docs/screenshots/05_tokens_costo_y_latencia.jpg) | 38 trazas, 362.216 tokens, mediana de 18.220 tokens por traza, latencia P50 de 33 s y P99 de 259 s. El 3% de error es el job interrumpido a propósito. El costo que muestra LangSmith es su propia estimación |

## Escenarios de prueba

`python scripts/run_scenarios.py` corre los escenarios 1 a 4 en paralelo contra la API y el primer turno del 5. Después de reiniciar `./run.sh`, `python scripts/run_scenarios.py --follow-up` corre el segundo turno. La evidencia completa (jobs, propuestas, uso, historial) está en [docs/evidence/scenarios.json](docs/evidence/scenarios.json).

| # | Agencia | Pedido | Resultado | Pasos del supervisor | Llamadas al LLM | Tiempo |
|---|---|---|---|---|---|---|
| 1 | Rumbo Sur | Cusco y Machu Picchu, 2 personas, upgrade de hotel, mayo | 4390 USD, seña 1317 (30%), 8 días con las 3 excursiones; el día 1 es solo llegada y aclimatación. Aprobada | 4 | 12 | 224 s |
| 2 | Andes Travel | Aconcagua Trekking, 3 personas, enero (temporada alta), pago por transferencia | 1250 × 1,20 × 3 = 4500 − 8% = 4140 USD, seña 1656 (40%); Confluencia el día 4, como exige la regla. Rechazada: queda como borrador | 4 | 12 | 271 s |
| 3 | Rumbo Sur | "Un cliente cancela un paquete de 2000 USD 20 días antes, ¿cuánto se le devuelve?" | "...tienen un reintegro del 70%... el reembolso es de 1.400 dólares." Sin propuesta ni aprobación | 2 | 5 | 85 s |
| 4 | Andes Travel | Cusco y Machu Picchu (es de Rumbo Sur) | "El destino Cusco y Machu Picchu no se encuentra disponible en la documentación de la agencia." No cotiza | 2 | 8 | 177 s |
| 5a | Rumbo Sur | Bariloche Clásico, 2 personas, abril | 1780 USD, seña 534. Rechazada ("el cliente va a confirmar cuántos viajan") | 4 | 13 | 86 s |
| 5b | Rumbo Sur | *(reinicio de API y worker)* "Ahora son 4 pasajeros y pagan el total en efectivo" | 3560 − 5% = 3382 USD, seña 1014,60; mismo itinerario de 7 días. Aprobada | 2 | 4 | 42 s |

Los tiempos incluyen el rate limiter de 10 pedidos por minuto compartido entre los 5 jobs simultáneos (plan gratuito de Gemini). El escenario 4 muestra el aislamiento entre agencias: el mismo pedido que en Rumbo Sur da una cotización, en Andes Travel no encuentra el paquete.

## Tests

```bash
python -m pytest -m "not integration"   # 71 tests offline: sin LLM, sin Pinecone y sin Redis real
python -m pytest                        # 73: suma la búsqueda real en Pinecone y el reinicio del checkpointer en Redis (necesita .env)
```

| Archivo | Qué prueba |
|---|---|
| `test_agencies.py` | Perfiles válidos, hash de API keys, rotación e invalidación de keys |
| `test_rag.py` | Loader y splitter sobre los documentos reales, ingesta incremental, BM25 async, aislamiento del catálogo por agencia; *integration:* búsqueda híbrida real por namespace |
| `test_agents.py` | Reglas de precio por agencia, validación de inputs de tools, itinerario consecutivo, validación automática, reglas del supervisor y el grafo completo con un modelo guionado: aprobación, rechazo, pregunta sin propuesta, tope de pasos, investigador que llega a su límite de búsquedas y segundo turno |
| `test_jobs.py` | Suma de uso y estimación de costo, conversaciones por agencia, un job trabajando por conversación, una aprobación por job, mensaje nuevo que deja como borrador la propuesta pendiente, lista de procesamiento y ack, cola de descarte, recuperación al arrancar, apagado en medio de un job, loop que sobrevive a errores de Redis, latido, serializador del checkpoint y el worker de punta a punta |
| `test_persistence.py` | *integration:* conversación y aprobación pendiente que sobreviven al cierre y reapertura del checkpointer en Redis real |
| `test_api.py` | Autenticación, `/health` con el worker caído, ids que no son UUID, polling, listado de conversaciones y jobs por agencia, pantalla y keys de demo apagadas por defecto, `409` por conversación ocupada y por aprobación fuera de estado, aislamiento entre agencias, validación `422` e historial desde el checkpoint |

Los 73 tests pasan en Python 3.12.16 y 3.14.7. La primera corrida descarga el encoding `cl100k_base` de tiktoken (lo usa el splitter): sin internet, hace falta tenerlo en la caché (`TIKTOKEN_CACHE_DIR`).

Los tests del grafo usan `ScriptedChatModel` ([tests/fakes.py](tests/fakes.py)), un modelo que devuelve respuestas y tool calls en un orden fijo: prueban el flujo, las tools y las validaciones sin depender de un LLM.

## Evidencia por criterio de la rúbrica

| Criterio | Peso | Dónde está |
|---|---|---|
| Arquitectura y coherencia del sistema | 30% | Un paquete (`src/travel_intelligence/`) con LLM, RAG, agentes, jobs y API en un flujo: [Arquitectura](#arquitectura), [Grafo de agentes](#grafo-de-agentes), [Decisiones técnicas](#decisiones-técnicas). 5 escenarios de punta a punta |
| Robustez técnica: asincronía y validación | 25% | `async`/`await` en API, worker, grafo, tools, RAG (`AsyncPinecone`, `aembed_query`) y Redis; Pydantic en settings, API (`api/schemas.py`), inputs de tools (`QuoteInput`, `SearchInput`), salidas de agentes (`ResearchNotes`, `Itinerary`, `SupervisorDecision`, `Proposal`) y jobs (`jobs/models.py`) |
| Persistencia y observabilidad | 20% | `AsyncRedisSaver` con TTL y serializador restringido ([Persistencia](#persistencia)); conversación que sobrevive al reinicio (escenario 5 y `test_persistence.py` contra Redis real); cola que no pierde pedidos y latido del worker en `/health`; LangSmith con tags y metadata por agencia, uso y costo por job ([Observabilidad](#observabilidad-y-costos)) |
| Documentación y despliegue | 15% | Este README con los diagramas; `./run.sh` como único comando; OpenAPI en `/docs` y pantalla web en `/` |
| Entorno y estándares de código | 10% | `requires-python >= 3.12`, dependencias en `pyproject.toml` con versión mínima y máxima (y extra `dev`), `pydantic-settings` y `.env.example` sin valores fijos en el código, layout `src/` |

## Configuración

Todas las variables están en [.env.example](.env.example) y se validan al arrancar (`settings.py`).

| Variable | Default | Uso |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `gemini` / — | Proveedor (`gemini`, `openai`, `anthropic`) y modelo de los agentes |
| `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_TIMEOUT_SECONDS` | `0`, `2048`, `60` | Parámetros del modelo |
| `LLM_REQUESTS_PER_MINUTE` | `10` | Rate limiter compartido por todos los jobs |
| `LLM_INPUT_PRICE_PER_MTOK`, `LLM_OUTPUT_PRICE_PER_MTOK` | `0` | Tarifa paga en USD por millón de tokens, para estimar el costo por job (0 = sin estimación) |
| `EMBEDDING_PROVIDER` / `EMBEDDING_MODEL` | `gemini` / — | Embeddings (`gemini` u `openai`) |
| `GOOGLE_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | — | Solo la del proveedor elegido es obligatoria |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, `PINECONE_CLOUD`, `PINECONE_REGION` | — / — / `aws` / `us-east-1` | Índice serverless |
| `RAG_TOP_K`, `RAG_BM25_WEIGHT`, `RAG_CORPUS_TTL_SECONDS` | `5`, `0.3`, `600` | Búsqueda híbrida y refresco del corpus de BM25 |
| `REDIS_URL` | — | Redis 8 con Search y JSON |
| `JOB_TTL_SECONDS`, `MAX_CONCURRENT_JOBS`, `SUPERVISOR_MAX_STEPS` | `604800`, `5`, `8` | Vencimiento de jobs y checkpoints, jobs en paralelo, tope del supervisor |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | `false`, —, `travel-intelligence-system` | Trazas |
| `PROMPT_VERSION`, `LOG_LEVEL` | `v1`, `INFO` | Tag de versión de prompts en las trazas, nivel de log |
| `DEMO_LOCAL_KEYS` | `false` | La pantalla lee las keys de `.agency_keys.json` (solo desde `localhost`) |

## Estructura del proyecto

```
src/travel_intelligence/
  settings.py           configuración validada (pydantic-settings)
  llm.py                modelo de chat (con rate limiter) y embeddings por proveedor
  redis_client.py       conexión async a Redis
  logging_config.py     formato de logs
  observability.py      LangSmith, config de cada ejecución, tokens y costo
  agencies/             perfil de agencia y registro con API keys
  rag/                  ingesta incremental, retrievers BM25 y Pinecone async, RAG por agencia
  agents/               esquemas, tools, prompts, especialistas, supervisor, validación, propuesta y grafo
  jobs/                 modelos, store en Redis, checkpointer y worker
  api/                  FastAPI, esquemas de la API y la pantalla web (static/index.html)
scripts/
  bootstrap.py          índice, agencias, ingesta y API keys
  run_scenarios.py      los 5 escenarios contra la API
  export_traces.py      exporta las trazas de LangSmith
data/agencies/          una carpeta por agencia: agency.json + documentos .md
docs/                   diagrama del grafo, evidencia de escenarios y trazas, capturas
tests/                  71 tests offline + 2 de integración
run.sh                  levanta todo con un solo comando
```

## Limitaciones y próximos pasos

- **Canales.** La propuesta queda en la API y en la pantalla; enviarla por WhatsApp o email es una integración con el sistema que ya use la agencia. "Registrar la reserva" cambia el estado del job: no hay integración con un sistema de reservas ni con un medio de pago.
- **Proveedores.** Los precios salen de los documentos de la agencia, no de tarifas en vivo de GDS o mayoristas.
- **Validación de itinerarios.** La revisión automática compara palabras clave de las excursiones; una regla como "Confluencia nunca antes del día 3" la revisa el supervisor con la rúbrica, no una regla determinística.
- **Escala.** Un worker con concurrencia configurable. La recuperación al arrancar supone un solo worker por cola: con varios, cada uno necesita su propia lista de procesamiento para no marcar como interrumpidos los pedidos de otro. El rate limiter es por proceso, así que con varios workers hay que repartir `LLM_REQUESTS_PER_MINUTE`.
- **Corpus de BM25.** Se refresca cada `RAG_CORPUS_TTL_SECONDS`: un documento nuevo tarda hasta ese tiempo en aparecer en la búsqueda por palabras clave (en la vectorial aparece enseguida).

## Origen

El sistema integra y refactoriza las pre-entregas de las unidades 4 (RAG híbrido en Pinecone), 6 (orquestador multi-agente con Supervisor) y 7 (API asíncrona con jobs en Redis, observabilidad y aprobación humana) del repositorio [luurdz/llm-client](https://github.com/luurdz/llm-client).
