import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List, Union
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

# Define the shared state between agents
class AgentState(TypedDict):
    topic: str
    research_notes: str
    draft: str
    critique: str
    revision_count: int
    final_article: str

# Load environment variables from .env file
load_dotenv()

# Initialize the LLM (set GROQ_API_KEY in your .env file)
api_key = os.getenv("GROQ_API_KEY")
llm = ChatGroq(model="llama-3.1-8b-instant") if api_key else None

# 1. Researcher Agent
def researcher(state: AgentState):
    print("--- RESEARCHER: Gathering information ---")
    topic = state["topic"]
    
    if llm:
        try:
            response = llm.invoke([
                HumanMessage(content=f"Act as a professional researcher. Provide 4-5 detailed bullet points about: {topic}")
            ])
            state["research_notes"] = response.content
        except Exception as e:
            print(f"!!! RESEARCHER ERROR: {e}")
            print("Falling back to simulation mode...\n")
            state["research_notes"] = f"Research findings for {topic}:\n- Key benefit 1\n- Key trend 2\n- Market analysis\n- Expert opinions."
    else:
        # Fallback simulation
        state["research_notes"] = f"Research findings for {topic}:\n- Key benefit 1\n- Key trend 2\n- Market analysis\n- Expert opinions."
    
    return state

# 2. Writer Agent
def writer(state: AgentState):
    print("--- WRITER: Drafting the article ---")
    topic = state["topic"]
    research = state["research_notes"]
    critique = state.get("critique", "")
    
    if llm:
        try:
            prompt = f"Act as a professional writer. Write a short article about {topic} based on these research notes: {research}."
            if critique:
                prompt += f"\n\nPlease also incorporate this feedback: {critique}"
            
            response = llm.invoke([HumanMessage(content=prompt)])
            state["draft"] = response.content
        except Exception as e:
            print(f"!!! WRITER ERROR: {e}")
            if critique:
                state["draft"] = f"REVISED DRAFT (incorporating: {critique[:20]}...)\nBody: {research}\nConclusion: Final thoughts."
            else:
                state["draft"] = f"INITIAL DRAFT\nTopic: {topic}\nBody: {research}"
    else:
        # Fallback simulation
        if critique:
            state["draft"] = f"REVISED DRAFT (incorporating: {critique[:20]}...)\nBody: {research}\nConclusion: Final thoughts."
        else:
            state["draft"] = f"INITIAL DRAFT\nTopic: {topic}\nBody: {research}"
    
    state["revision_count"] = state.get("revision_count", 0) + 1
    return state

# 3. Editor Agent
def editor(state: AgentState):
    print("--- EDITOR: Reviewing content ---")
    draft = state["draft"]
    
    if llm:
        try:
            response = llm.invoke([
                HumanMessage(content=f"Act as a professional editor. Review this draft and provide feedback. If it is high quality, respond with exactly 'Good'. Otherwise, provide specific improvements.\n\nDraft: {draft}")
            ])
            state["critique"] = response.content.strip()
        except Exception as e:
            print(f"!!! EDITOR ERROR: {e}")
            if "REVISED" in draft:
                state["critique"] = "Good"
            else:
                state["critique"] = "Needs more detail in the conclusion."
    else:
        # Fallback simulation
        if "REVISED" in draft:
            state["critique"] = "Good"
        else:
            state["critique"] = "Needs more detail in the conclusion."
    
    return state

# 4. Publisher Agent
def publisher(state: AgentState):
    print("--- PUBLISHER: Finalizing for output ---")
    state["final_article"] = f"=== FINAL PUBLISHED ARTICLE ===\n{state['draft']}\n==============================="
    return state

# Routing logic
def should_continue(state: AgentState):
    if "Good" in state["critique"] or state["revision_count"] >= 2:
        return "publisher"
    return "writer"

# Build the graph
def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("researcher", researcher)
    workflow.add_node("writer", writer)
    workflow.add_node("editor", editor)
    workflow.add_node("publisher", publisher)

    workflow.set_entry_point("researcher")
    workflow.add_edge("researcher", "writer")
    workflow.add_edge("writer", "editor")
    
    workflow.add_conditional_edges(
        "editor",
        should_continue,
        {
            "writer": "writer",
            "publisher": "publisher"
        }
    )
    
    workflow.add_edge("publisher", END)

    return workflow.compile()

def main():
    print("Welcome to the AI Content Creation Team (Multi-Agent System)")
    print("------------------------------------------------------------")
    
    if not api_key:
        print("Note: GROQ_API_KEY not found. Running in simulation mode.\n")

    user_topic = input("Enter a topic you want to generate an article for: ")
    
    if not user_topic:
        print("Topic cannot be empty!")
        return

    app = build_graph()
    
    initial_state = {
        "topic": user_topic, 
        "research_notes": "", 
        "draft": "", 
        "critique": "", 
        "revision_count": 0,
        "final_article": ""
    }
    
    final_output = app.invoke(initial_state)
    
    print("\n" + final_output["final_article"])

if __name__ == "__main__":
    main()
