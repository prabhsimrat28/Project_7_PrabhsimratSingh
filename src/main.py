from src.agents.graph import workflow

if __name__ == "__main__":
    print("Incedo Enterprise Assistant ready. Type 'exit' to quit.\n")
    while True:
        user_query = input("Ask a question: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            break
        if not user_query:
            continue

        # Each invoke() starts a clean, reset AgentState
        result = workflow.invoke({"query": user_query})

        analysis = result.get("query_analysis")
        response = result.get("agent_response")

        if analysis and analysis.intent == "out_of_scope":
            print(f"\n[Rejected - Out of Scope]\n{response.answer}\n")
        else:
            print(f"\n[Intent: {analysis.intent}] (Confidence: {response.confidence_score})")
            print(response.answer)
            print(f"Tools used: {response.tools_used}\n")