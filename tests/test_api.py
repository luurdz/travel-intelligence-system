import httpx
import pytest
from fakeredis import FakeAsyncRedis
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph

from travel_intelligence.agencies.registry import issue_api_key, save_agency
from travel_intelligence.api.app import app
from travel_intelligence.jobs.models import JobStatus
from travel_intelligence.jobs.store import JobStore


@pytest.fixture
async def setup(rumbo_sur, andes_travel):
    redis = FakeAsyncRedis(decode_responses=True)
    keys = {}
    for agency in (rumbo_sur, andes_travel):
        await save_agency(redis, agency)
        keys[agency.agency_id] = await issue_api_key(redis, agency.agency_id)
    app.state.redis = redis
    app.state.store = JobStore(redis, 3600)
    app.state.checkpointer = InMemorySaver()
    app.state.tracing = False
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, keys


def auth(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


async def test_health_needs_no_key_and_reports_a_dead_worker(setup):
    client, _ = setup
    assert (await client.get("/health")).json() | {"version": None} == {
        "status": "degraded", "redis": True, "worker": False, "tracing": False, "version": None
    }

    await app.state.store.beat(30)

    assert (await client.get("/health")).json()["status"] == "ok"


async def test_ids_that_are_not_uuids_are_rejected(setup):
    client, keys = setup
    assert (await client.get("/v1/jobs/not-a-uuid", headers=auth(keys["rumbo-sur"]))).status_code == 422


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "tis_invented"}])
async def test_requests_without_a_valid_key_are_rejected(setup, headers):
    client, _ = setup
    assert (await client.post("/v1/conversations", json={}, headers=headers)).status_code == 401


async def test_key_identifies_the_agency(setup):
    client, keys = setup
    response = await client.get("/v1/agency", headers=auth(keys["andes-travel"]))
    assert response.json()["deposit_rate"] == 0.4


async def test_message_is_queued_and_job_can_be_polled(setup):
    client, keys = setup
    conversation = (await client.post("/v1/conversations", json={"client_reference": "C-1"}, headers=auth(keys["rumbo-sur"]))).json()

    accepted = await client.post(
        f"/v1/conversations/{conversation['conversation_id']}/messages", json={"text": "Cusco para 2"}, headers=auth(keys["rumbo-sur"])
    )

    assert accepted.status_code == 202
    job = (await client.get(f"/v1/jobs/{accepted.json()['job_id']}", headers=auth(keys["rumbo-sur"]))).json()
    assert job["status"] == "PENDING"
    assert job["usage"]["llm_calls"] == 0


async def test_second_message_while_a_job_runs_is_a_conflict(setup):
    client, keys = setup
    conversation_id = (await client.post("/v1/conversations", json={}, headers=auth(keys["rumbo-sur"]))).json()["conversation_id"]
    url = f"/v1/conversations/{conversation_id}/messages"
    await client.post(url, json={"text": "Cusco para 2"}, headers=auth(keys["rumbo-sur"]))

    response = await client.post(url, json={"text": "Ahora somos 3"}, headers=auth(keys["rumbo-sur"]))

    assert response.status_code == 409


async def test_agencies_cannot_see_each_other_data(setup):
    client, keys = setup
    conversation_id = (await client.post("/v1/conversations", json={}, headers=auth(keys["rumbo-sur"]))).json()["conversation_id"]
    job_id = (
        await client.post(f"/v1/conversations/{conversation_id}/messages", json={"text": "Cusco"}, headers=auth(keys["rumbo-sur"]))
    ).json()["job_id"]

    assert (await client.get(f"/v1/conversations/{conversation_id}", headers=auth(keys["andes-travel"]))).status_code == 404
    assert (await client.get(f"/v1/jobs/{job_id}", headers=auth(keys["andes-travel"]))).status_code == 404


@pytest.mark.parametrize("body", [{"text": "ok"}, {"text": "x" * 2001}, {}])
async def test_invalid_message_is_rejected(setup, body):
    client, keys = setup
    conversation_id = (await client.post("/v1/conversations", json={}, headers=auth(keys["rumbo-sur"]))).json()["conversation_id"]
    response = await client.post(f"/v1/conversations/{conversation_id}/messages", json=body, headers=auth(keys["rumbo-sur"]))
    assert response.status_code == 422


async def test_approval_only_when_the_job_is_waiting(setup):
    client, keys = setup
    conversation_id = (await client.post("/v1/conversations", json={}, headers=auth(keys["rumbo-sur"]))).json()["conversation_id"]
    job_id = (
        await client.post(f"/v1/conversations/{conversation_id}/messages", json={"text": "Cusco"}, headers=auth(keys["rumbo-sur"]))
    ).json()["job_id"]
    url = f"/v1/jobs/{job_id}/approval"

    assert (await client.post(url, json={"approved": True}, headers=auth(keys["rumbo-sur"]))).status_code == 409

    store: JobStore = app.state.store
    await store.update_job(await store.get_job(job_id), JobStatus.WAITING_APPROVAL)
    assert (await client.post(url, json={"approved": True}, headers=auth(keys["rumbo-sur"]))).status_code == 202
    assert (await client.post(url, json={"approved": False}, headers=auth(keys["rumbo-sur"]))).status_code == 409


async def test_conversations_are_listed_per_agency_with_their_jobs(setup):
    client, keys = setup
    rumbo, andes = auth(keys["rumbo-sur"]), auth(keys["andes-travel"])
    first = (await client.post("/v1/conversations", json={"client_reference": "C-1"}, headers=rumbo)).json()["conversation_id"]
    second = (await client.post("/v1/conversations", json={"client_reference": "C-2"}, headers=rumbo)).json()["conversation_id"]
    await client.post("/v1/conversations", json={}, headers=andes)
    await client.post(f"/v1/conversations/{first}/messages", json={"text": "Cusco para 2"}, headers=rumbo)

    listed = (await client.get("/v1/conversations", headers=rumbo)).json()
    jobs = (await client.get(f"/v1/conversations/{first}/jobs", headers=rumbo)).json()

    assert [c["conversation_id"] for c in listed] == [second, first]
    assert [j["message"] for j in jobs] == ["Cusco para 2"]
    assert (await client.get(f"/v1/conversations/{first}/jobs", headers=andes)).status_code == 404


async def test_screen_is_served_and_demo_keys_are_off_by_default(setup):
    client, _ = setup
    app.state.settings = None
    assert "Copiloto de cotización" in (await client.get("/")).text
    assert (await client.get("/ui/config")).json()["demo_keys"] is None


async def test_conversation_history_comes_from_the_checkpoint(setup):
    client, keys = setup
    conversation_id = (await client.post("/v1/conversations", json={}, headers=auth(keys["rumbo-sur"]))).json()["conversation_id"]

    async def reply(state: MessagesState) -> dict:
        return {"messages": [AIMessage("-> researcher", name="supervisor"), AIMessage("Propuesta lista", name="copilot")]}

    graph = StateGraph(MessagesState)
    graph.add_node("reply", reply)
    graph.add_edge(START, "reply")
    config = {"configurable": {"thread_id": f"rumbo-sur:{conversation_id}"}}
    await graph.compile(checkpointer=app.state.checkpointer).ainvoke({"messages": [HumanMessage("Cusco para 2")]}, config)

    history = (await client.get(f"/v1/conversations/{conversation_id}", headers=auth(keys["rumbo-sur"]))).json()["messages"]
    assert [(m["role"], m["text"]) for m in history] == [("seller", "Cusco para 2"), ("copilot", "Propuesta lista")]

    detailed = (await client.get(f"/v1/conversations/{conversation_id}?include_agents=true", headers=auth(keys["rumbo-sur"]))).json()
    assert [m["name"] for m in detailed["messages"]] == [None, "supervisor", "copilot"]
