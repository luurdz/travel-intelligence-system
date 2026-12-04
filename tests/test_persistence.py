"""Persistencia real: el checkpointer de Redis conserva la conversación cuando se cierra y se vuelve a abrir."""

import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from travel_intelligence.jobs.checkpointer import open_checkpointer


def build_graph(checkpointer):
    async def reply(state: MessagesState) -> dict:
        turn = sum(isinstance(m, HumanMessage) for m in state["messages"])
        return {"messages": [AIMessage(f"Respuesta al turno {turn}")]}

    async def approval(state: MessagesState) -> dict:
        decision = interrupt({"question": "¿Enviar?"})
        return {"messages": [AIMessage(f"Decisión: {decision['approved']}")]}

    graph = StateGraph(MessagesState)
    graph.add_node("reply", reply)
    graph.add_node("approval", approval)
    graph.add_edge(START, "reply")
    graph.add_edge("reply", "approval")
    return graph.compile(checkpointer=checkpointer)


@pytest.mark.integration
async def test_conversation_and_pending_approval_survive_a_restart(settings):
    config = {"configurable": {"thread_id": f"test:{uuid.uuid4()}"}}

    async with open_checkpointer(settings) as saver:
        state = await build_graph(saver).ainvoke({"messages": [HumanMessage("Cusco para 2")]}, config)
        assert "__interrupt__" in state

    # A new saver is a new process: nothing is kept in memory between the two blocks.
    async with open_checkpointer(settings) as saver:
        graph = build_graph(saver)
        try:
            state = await graph.ainvoke(Command(resume={"approved": False}), config)
            assert [m.text for m in state["messages"]] == ["Cusco para 2", "Respuesta al turno 1", "Decisión: False"]

            state = await graph.ainvoke({"messages": [HumanMessage("Ahora somos 3")]}, config)
            assert state["messages"][-1].text == "Respuesta al turno 2"
        finally:
            await saver.adelete_thread(config["configurable"]["thread_id"])
