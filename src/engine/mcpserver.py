"""Graph-Scoped FastMCP Server for Sentinel Recover v2.

Preserves Sentinel Recover's graph-scoped session-preloading pattern [1]
(managing PostgreSQL/SQLite, Stripe, and Resend inside one preloaded MCP session
to eliminate async task-group collision failures) while adding structured Table I
dispute_history write-back support.
"""

from __future__ import annotations

import os
import json
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
import stripe
import resend
import psycopg

load_dotenv()

mcp = FastMCP("QLoRA-Domain-Induction-Engine")

stripe.api_key = os.getenv("STRIPE_SECRET_KEY", "")
DB_URL = os.getenv("DATABASE_URL", "")
resend.api_key = os.getenv("RESEND_API_KEY", "")


@mcp.tool()
async def access_database(sql_command: str) -> str:
    """Execute SQL commands on the PostgreSQL database."""
    if not DB_URL or DB_URL.startswith("sqlite"):
        return "Database Notice: Using local SQLAlchemy repository (PostgreSQL DATABASE_URL not configured)."
    try:
        with psycopg.connect(DB_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(sql_command)
                if cur.description:
                    columns = [desc[0] for desc in cur.description]
                    results = cur.fetchall()
                    return json.dumps([dict(zip(columns, row)) for row in results], default=str)
                conn.commit()
                return "Database command executed successfully."
    except Exception as e:
        return f"Database Error: {str(e)}"


@mcp.tool()
async def get_payment_details(payment_intent_id: str) -> str:
    """Fetch status and amount of a Stripe PaymentIntent to verify refund eligibility."""
    if not stripe.api_key:
        return f"[SIMULATED STRIPE] Payment Status: succeeded, PaymentIntent: {payment_intent_id}"
    try:
        intent = stripe.PaymentIntent.retrieve(payment_intent_id)
        return (
            f"Payment Status: {intent.status}, "
            f"Amount: ${intent.amount / 100:.2f}, Currency: {intent.currency}"
        )
    except Exception as e:
        return f"Stripe Error: {str(e)}"


@mcp.tool()
async def process_refund(payment_intent_id: str, amount_cents: int = 0) -> str:
    """Execute a full (amount_cents=0) or partial refund in Stripe."""
    if not stripe.api_key:
        return f"[SIMULATED STRIPE] Refund successful. ID: re_sim_{payment_intent_id[-8:]}, Status: succeeded"
    try:
        refund_params = {"payment_intent": payment_intent_id}
        if amount_cents > 0:
            refund_params["amount"] = amount_cents
        refund = stripe.Refund.create(**refund_params)
        return f"Refund successful. ID: {refund.id}, Status: {refund.status}"
    except Exception as e:
        return f"Stripe Refund Error: {str(e)}"


@mcp.tool()
async def send_email(email: str, subject: str, body: str) -> str:
    """Send customer notification email via Resend."""
    if not resend.api_key:
        return f"[SIMULATED EMAIL] Sent to {email} | Subject: {subject}"
    try:
        params = {
            "from": os.getenv("EMAIL_FROM", "abinav.korati@gmail.com"),
            "to": [email],
            "subject": subject,
            "text": body,
        }
        email_response = resend.Emails.send(params)
        return f"Success: Email sent to {email}, ID: {email_response['id']}"
    except Exception as e:
        return f"Email Error: {str(e)}"


if __name__ == "__main__":
    mcp.run()
