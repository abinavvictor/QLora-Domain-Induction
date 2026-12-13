"""CLI Entrypoint for QLoRA Domain Induction — Sentinel Recover v2.

Supports both:
  1. Direct local / PostgreSQL execution (default, zero-setup with SQLite fallback)
  2. Graph-scoped MCP server preloading (`--use-mcp`, Sentinel Recover [1] pattern)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from dotenv import load_dotenv

from src.config import get_settings
from src.data.synthetic_seeder import seed_demo_database
from src.db.repository import get_repository
from src.engine.graph import run_dispute_workflow
from src.models.provider import create_auditor_provider

load_dotenv()


async def run_cli(args: argparse.Namespace) -> None:
    settings = get_settings()
    repo = get_repository(database_url=args.database_url)

    if args.seed_demo:
        seeded = seed_demo_database(repo, num_history_records=args.seed_history)
        print(f"Seeded demo database: {json.dumps(seeded, indent=2)}")
        if not args.order_id:
            return

    order_id = args.order_id
    if not order_id:
        print("\n" + "=" * 56)
        order_id = input("Enter ORDER ID to investigate (e.g. ORD-1001, ORD-2001): ").strip()
        print("=" * 56 + "\n")
    if not order_id:
        print("Error: Order ID cannot be empty.")
        return

    provider = create_auditor_provider(provider_name=args.provider, settings=settings)

    if args.use_mcp:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        from langchain_mcp_adapters.tools import load_mcp_tools

        base_dir = os.path.dirname(os.path.abspath(__file__))
        script_path = os.path.join(base_dir, "src", "engine", "mcpserver.py")
        server_params = StdioServerParameters(
            command="uv",
            args=["run", "python", script_path],
            env=os.environ.copy(),
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await load_mcp_tools(session)
                print(f"Loaded {len(tools)} graph-scoped MCP tools.")
                final_state = await run_dispute_workflow(
                    order_id=order_id,
                    repository=repo,
                    auditor_provider=provider,
                    settings=settings,
                    mcp_session=session,
                    mcp_tools=tools,
                    amount_usd=args.amount_usd,
                    hitl_amount_threshold_usd=args.hitl_threshold,
                    confidence_tau=args.tau,
                )
    else:
        final_state = await run_dispute_workflow(
            order_id=order_id,
            repository=repo,
            auditor_provider=provider,
            settings=settings,
            amount_usd=args.amount_usd,
            hitl_amount_threshold_usd=args.hitl_threshold,
            confidence_tau=args.tau,
        )

    summary = {
        "order_id": order_id,
        "resolution_status": final_state.get("resolution_status"),
        "canonical_verdict": final_state.get("canonical_verdict"),
        "resolution_layer": final_state.get("resolution_layer"),
        "awaiting_human_review": final_state.get("awaiting_human_review", False),
        "review_id": final_state.get("review_id"),
        "amount_usd": final_state.get("amount_usd"),
        "model_id": final_state.get("model_id"),
        "step_count": final_state.get("step_count"),
        "escalation_reasons": final_state.get("escalation_reasons", []),
    }
    print("\nWorkflow Result:")
    print(json.dumps(summary, indent=2))
    if final_state.get("awaiting_human_review"):
        print(
            f"\nDispute paused at HITL node (review_id={final_state.get('review_id')}).\n"
            "Launch the Human Reviewer Dashboard to inspect & resolve:\n"
            "  uv run uvicorn src.api.dashboard_api:app --reload"
        )


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="QLoRA Domain Induction — Sentinel Recover v2 Dispute Resolution Engine"
    )
    parser.add_argument("--order-id", type=str, default=None, help="Order ID to investigate.")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["qlora_local", "qlora_peft", "groq", "mock", "mock_baseline", "mock_adversarial"],
        help="Auditor model provider (default: qlora_local — trained QLoRA model replacing Groq).",
    )
    parser.add_argument("--amount-usd", type=float, default=None, help="Override dispute dollar amount.")
    parser.add_argument("--hitl-threshold", type=float, default=None, help="Regulatory HITL dollar threshold.")
    parser.add_argument("--tau", type=float, default=None, help="Boundary checkpoint confidence threshold tau.")
    parser.add_argument("--database-url", type=str, default=None, help="Override DATABASE_URL.")
    parser.add_argument("--use-mcp", action="store_true", help="Enable graph-scoped FastMCP stdio session.")
    parser.add_argument("--seed-demo", action="store_true", help="Seed synthetic showcase orders & history.")
    parser.add_argument("--seed-history", type=int, default=120, help="Number of synthetic history rows to seed.")
    args = parser.parse_args()
    asyncio.run(run_cli(args))


if __name__ == "__main__":
    cli_main()
