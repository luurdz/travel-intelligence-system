"""Corre los 5 escenarios de prueba contra la API levantada con ./run.sh y guarda la evidencia.

Uso:
  python scripts/run_scenarios.py                # escenarios 1 a 4 en paralelo + primer turno del 5
  (reiniciar ./run.sh: Ctrl+C y volver a levantarlo)
  python scripts/run_scenarios.py --follow-up    # segundo turno del escenario 5, después del reinicio

Las API keys se leen de .agency_keys.json (lo genera scripts/bootstrap.py).
La evidencia queda en docs/evidence/scenarios.json.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

API_URL = "http://localhost:8000"
KEYS_FILE = Path(".agency_keys.json")
EVIDENCE_FILE = Path("docs/evidence/scenarios.json")
POLL_SECONDS = 3
TIMEOUT_SECONDS = 900

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": 1,
        "name": "Cotización completa aprobada",
        "agency": "rumbo-sur",
        "message": "Cotizá el paquete Cusco y Machu Picchu para 2 personas con upgrade de hotel, salida el 10 de mayo. Pagan con tarjeta.",
        "approval": {"approved": True, "note": "Enviar al cliente hoy"},
    },
    {
        "id": 2,
        "name": "Temporada alta, pago contado y propuesta rechazada",
        "agency": "andes-travel",
        "message": "Cotizá Aconcagua Trekking para 3 personas, salida el 12 de enero. Pagan el total por transferencia.",
        "approval": {"approved": False, "note": "El cliente prefiere esperar a marzo"},
    },
    {
        "id": 3,
        "name": "Pregunta de política (solo RAG)",
        "agency": "rumbo-sur",
        "message": "Un cliente cancela un paquete de 2000 dólares 20 días antes de la salida. ¿Cuánto se le devuelve?",
    },
    {
        "id": 4,
        "name": "Destino fuera del catálogo de la agencia",
        "agency": "andes-travel",
        "message": "Cotizá Cusco y Machu Picchu para 2 personas en mayo.",
    },
]
FOLLOW_UP = {
    "id": 5,
    "name": "Conversación de dos turnos con reinicio del servidor en el medio",
    "agency": "rumbo-sur",
    "first": "Cotizá Bariloche Clásico para 2 personas, salida el 18 de abril.",
    "first_approval": {"approved": False, "note": "El cliente va a confirmar cuántos viajan"},
    "second": "Ahora son 4 pasajeros y pagan el total en efectivo.",
    "approval": {"approved": True, "note": None},
}


async def wait_for_job(client: httpx.AsyncClient, job_id: str, statuses: tuple[str, ...]) -> dict[str, Any]:
    deadline = time.monotonic() + TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        job = (await client.get(f"/v1/jobs/{job_id}")).raise_for_status().json()
        if job["status"] in statuses:
            return job
        await asyncio.sleep(POLL_SECONDS)
    raise TimeoutError(f"Job {job_id} did not reach {statuses}")


async def send(client: httpx.AsyncClient, conversation_id: str, text: str, approval: dict | None) -> dict[str, Any]:
    started = time.monotonic()
    accepted = (await client.post(f"/v1/conversations/{conversation_id}/messages", json={"text": text})).raise_for_status().json()
    job = await wait_for_job(client, accepted["job_id"], ("WAITING_APPROVAL", "DONE", "FAILED"))
    waiting = job if job["status"] == "WAITING_APPROVAL" else None
    if waiting and approval:
        (await client.post(f"/v1/jobs/{job['job_id']}/approval", json=approval)).raise_for_status()
        job = await wait_for_job(client, job["job_id"], ("DONE", "FAILED"))
    return {"message": text, "seconds": round(time.monotonic() - started, 1), "proposal_for_approval": waiting and waiting["approval_request"], "job": job}


def client_for(keys: dict[str, str], agency: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=API_URL, headers={"X-API-Key": keys[agency]}, timeout=30)


async def run_scenario(keys: dict[str, str], scenario: dict[str, Any]) -> dict[str, Any]:
    async with client_for(keys, scenario["agency"]) as client:
        conversation = (await client.post("/v1/conversations", json={"client_reference": f"escenario-{scenario['id']}"})).json()
        turn = await send(client, conversation["conversation_id"], scenario["message"], scenario.get("approval"))
    print(f"[{scenario['id']}] {scenario['name']}: {turn['job']['status']} en {turn['seconds']} s")
    return {**scenario, "conversation_id": conversation["conversation_id"], "turns": [turn]}


async def main(follow_up: bool) -> None:
    keys = json.loads(KEYS_FILE.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE_FILE.read_text(encoding="utf-8")) if EVIDENCE_FILE.exists() else {}

    if not follow_up:
        results = await asyncio.gather(*(run_scenario(keys, s) for s in SCENARIOS))
        async with client_for(keys, FOLLOW_UP["agency"]) as client:
            conversation = (await client.post("/v1/conversations", json={"client_reference": "escenario-5"})).json()
            first = await send(client, conversation["conversation_id"], FOLLOW_UP["first"], FOLLOW_UP["first_approval"])
        print(f"[5] primer turno: {first['job']['status']}. Reiniciá ./run.sh y corré --follow-up")
        evidence = {
            "scenarios": list(results),
            "follow_up": {**FOLLOW_UP, "conversation_id": conversation["conversation_id"], "turns": [first]},
        }
    else:
        scenario = evidence["follow_up"]
        async with client_for(keys, scenario["agency"]) as client:
            second = await send(client, scenario["conversation_id"], scenario["second"], scenario["approval"])
            history = (await client.get(f"/v1/conversations/{scenario['conversation_id']}")).json()
        scenario["turns"] = scenario["turns"][:1] + [second]
        scenario["history_after_restart"] = history["messages"]
        print(f"[5] segundo turno después del reinicio: {second['job']['status']} en {second['seconds']} s")

    EVIDENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_FILE.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--follow-up", action="store_true", help="corre el segundo turno del escenario 5")
    asyncio.run(main(parser.parse_args().follow_up))
