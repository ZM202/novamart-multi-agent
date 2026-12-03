"""
agent_orchestrator.py
=====================
Enterprise Multi-Agent Customer Support System
Built with Strands Agents SDK + Amazon Bedrock AgentCore

Architecture implemented:

  Customer Request
        │
  OrchestratorAgent  (Claude Haiku 4.5 - fast routing, manages WorkflowState)
        │
   ┌────┼────────────────────┬────────────────────────┐
   │    │                    │                        │
InventoryAgent   PolicyAgent   RefundAgent  CommunicationAgent
(DynamoDB)    (Multi-Agent RAG)  (DynamoDB)   (composes response)
                    │
         ┌──────────┼──────────┐
    ReturnsPolicyRetriever  ShippingPolicyRetriever  WarrantyPolicyRetriever
        (KB: returns)           (KB: shipping)           (KB: warranty)
         └──────────── all run in PARALLEL ────────────┘

Shared state flows through DynamoDB WorkflowStateTable.
OrchestratorAgent creates state at start, each routing tool reads and
updates it after the worker responds.

Commands:
  python src/agent_orchestrator.py test            # 3 scenarios, local run, traced to X-Ray
  python src/agent_orchestrator.py chat            # interactive terminal chat
  python src/agent_orchestrator.py deploy          # Tasks 3-6 deployment pipeline (uses the AgentCore CLI)
  python src/agent_orchestrator.py invoke "<msg>"  # call the deployed AgentCore Runtime
  python src/agent_orchestrator.py serve           # HTTP server (what AgentCore Runtime runs)

Deployment uses the AgentCore CLI (`agentcore`, npm package @aws/agentcore,
https://github.com/aws/agentcore-cli) through the pre-written helper
src/agentcore_cli.py - see the README for the prerequisites (Node.js 20+, uv).
"""

import boto3
import json
import time
import os
import sys
import uuid
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

# Ensure the parent directory is on sys.path so config.py and
# bedrock_kb_retrieval.py are importable regardless of where this
# script is invoked from (e.g. python src/agent_orchestrator.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Strands Agents SDK - see: https://github.com/strands-agents/sdk-python
from strands import Agent
from strands.models import BedrockModel
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

import config
from bedrock_kb_retrieval import retrieve_from_knowledge_base, format_kb_results

# Configure logging for debugging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────
# OUTPUT UTILITIES
# ─────────────────────────────────────────────────────
# Terminal trace UI, ANSI colour constants, and agent metadata
# are defined in agent_utils.py - keeping this file focused on
# agent architecture.
from agent_utils import (
    _C, _trace_print, _trace_writer, _real_stdout, _TraceWriter,
    _strip_xml_tags, AgentTrace, _AGENT_META,
)

# ─────────────────────────────────────────────────────
# OBSERVABILITY
# ─────────────────────────────────────────────────────
# `tool` is the Strands @tool decorator wrapped so that every tool call is
# recorded as an X-Ray subsegment (the orchestrator's route_to_* tools become
# the worker-agent nodes on the X-Ray Service Map) and logged at INFO level.
# Use it exactly like `strands.tool`:  @tool  above each tool function.
from agent_observability import (
    tool, tracer, setup_logging, flush_logs, print_trace_hint,
    apply_observability_config, wait_for_runtime_ready,
)


# ─────────────────────────────────────────────────────
# AWS CLIENTS
# ─────────────────────────────────────────────────────
bedrock_agent_client = boto3.client('bedrock-agent', region_name=config.AWS_REGION)
bedrock_runtime      = boto3.client('bedrock-runtime', region_name=config.AWS_REGION)
agentcore_client     = boto3.client('bedrock-agentcore', region_name=config.AWS_REGION)
agentcore_control    = boto3.client('bedrock-agentcore-control', region_name=config.AWS_REGION)
dynamodb             = boto3.resource('dynamodb', region_name=config.AWS_REGION)
logs_client          = boto3.client('logs', region_name=config.AWS_REGION)


# ═══════════════════════════════════════════════════════
#  WORKFLOW STATE - SHARED DynamoDB STATE OBJECT
#
#  WorkflowState stores the accumulated context for one customer session:
#    - What the InventoryAgent found (order status, eligibility, customer tier)
#    - What the PolicyAgent found (relevant policy text)
#    - What the RefundAgent decided (approval/denial, reference number)
#    - The CommunicationAgent's final draft
#
#  The `version` field enables optimistic locking: every write is a
#  conditional DynamoDB update that fails if someone else updated first.
#  If the condition fails, the update is retried after a fresh read.
# ═══════════════════════════════════════════════════════

def _create_workflow_state(session_id: str, customer_id: str) -> dict:
    """
    Create a blank WorkflowState record at the start of a new customer session.

    Columns written on creation:
      session_id   - partition key
      customer_id  - who this session belongs to
      created_at   - ISO-8601 UTC timestamp (human-readable)
      version      - optimistic-locking counter (starts at 0)
      ttl          - Unix epoch for DynamoDB auto-expiry after 24 h

    The four agent columns (inventory_agent, policy_agent,
    refund_agent, communication_agent) are absent until each agent
    runs and writes its result - this keeps the initial row clean.
    """
    state = {
        'session_id':  session_id,
        'customer_id': customer_id,
        'created_at':  time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'version':     0,
        'ttl':         int(time.time()) + (24 * 3600),
    }
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    table.put_item(
        Item=state,
        ConditionExpression='attribute_not_exists(session_id)'
    )
    return state


def _read_workflow_state(session_id: str) -> Optional[dict]:
    """
    Read the current WorkflowState for a session.
    """
    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)
    response = table.get_item(Key={'session_id': session_id})
    return response.get('Item')


# Trace singleton - created after _read_workflow_state so AgentTrace.summary()
# can read DynamoDB WorkflowState. The read_state_fn avoids a circular import.
trace = AgentTrace(read_state_fn=_read_workflow_state)


def _update_workflow_state(session_id: str, updates: dict,
                           expected_version: int, max_retries: int = 3) -> dict:
    """
    Update WorkflowState with optimistic locking.
    """
    from boto3.dynamodb.conditions import Attr

    table = dynamodb.Table(config.WORKFLOW_STATE_TABLE)

    for attempt in range(max_retries):
        try:
            update_expr_parts = [f"{k} = :{k}" for k in updates]
            update_expr_parts.append("version = :new_version")
            update_expr = "SET " + ", ".join(update_expr_parts)

            expr_values = {f":{k}": v for k, v in updates.items()}
            expr_values[':new_version']      = expected_version + 1
            expr_values[':expected_version'] = expected_version

            table.update_item(
                Key={'session_id': session_id},
                UpdateExpression=update_expr,
                ConditionExpression='version = :expected_version',
                ExpressionAttributeValues=expr_values
            )
            return _read_workflow_state(session_id)

        except dynamodb.meta.client.exceptions.ConditionalCheckFailedException:
            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"WorkflowState update failed after {max_retries} retries "
                    f"(session: {session_id}). Too many concurrent writes."
                )
            logger.warning(
                f"WorkflowState version conflict on attempt {attempt+1}, retrying..."
            )
            current = _read_workflow_state(session_id)
            if current:
                expected_version = int(current['version'])
            time.sleep(0.1 * (attempt + 1))

    raise RuntimeError("WorkflowState update: unexpected exit from retry loop")


# ═══════════════════════════════════════════════════════
#  TASK 2 - MULTI-AGENT ORCHESTRATION
# ═══════════════════════════════════════════════════════


# ───────────────────────────────────────────────────────
#  2.A - INVENTORY AGENT
# ───────────────────────────────────────────────────────

def build_inventory_agent() -> Agent:
    """
    Build the Inventory Agent.

    Gathers order and customer facts from DynamoDB.
    Does not make refund or return eligibility decisions.
    """

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1
    )

    system_prompt = """
    You are NovaMart's Inventory Agent.

    Your responsibility is to retrieve accurate order and
    customer information from DynamoDB.

    Rules:
    - Use the provided tools to retrieve factual information.
    - Always use the supplied customer ID.
    - For a specific order, use check_order_status.
    - For customer tier information, use get_customer_tier.
    - For order history, use list_customer_orders.
    - For return or refund requests, retrieve both the order
      details and the customer's membership tier.
    - Report order status, product, dates, price, quantity,
      and customer tier when relevant.
    - Never invent missing information.
    - Never approve, deny, or initiate a refund.
    - Never make return eligibility decisions.
    - Return factual findings to the Orchestrator Agent.
    """

    @tool
    def check_order_status(customer_id: str, order_id: str) -> dict:
        """
        Retrieve a specific customer's order from DynamoDB.

        Args:
            customer_id: The customer's unique identifier.
            order_id: The order's unique identifier.

        Returns:
            Order details or a not-found message.
        """
        table = dynamodb.Table(config.ORDERS_TABLE)

        response = table.get_item(
            Key={
                "customer_id": customer_id,
                "order_id": order_id
            }
        )

        order = response.get("Item")

        if not order:
            return {
                "found": False,
                "message": "Order not found for this customer.",
                "customer_id": customer_id,
                "order_id": order_id
            }

        return {
            "found": True,
            "order": order
        }

    @tool
    def get_customer_tier(customer_id: str) -> dict:
        """
        Retrieve a customer's membership tier and account details.

        Args:
            customer_id: The customer's unique identifier.

        Returns:
            Customer profile or a not-found message.
        """
        table = dynamodb.Table(config.CUSTOMERS_TABLE)

        response = table.get_item(
            Key={"customer_id": customer_id}
        )

        customer = response.get("Item")

        if not customer:
            return {
                "found": False,
                "message": "Customer not found.",
                "customer_id": customer_id
            }

        return {
            "found": True,
            "customer_id": customer_id,
            "name": customer.get("name"),
            "tier": customer.get("tier"),
            "account_created": customer.get("account_created"),
            "total_orders": int(customer.get("total_orders", 0))
        }

    @tool
    def list_customer_orders(customer_id: str) -> dict:
        """
        Retrieve all orders belonging to a customer.

        Args:
            customer_id: The customer's unique identifier.

        Returns:
            Customer orders and the total number of orders found.
        """
        table = dynamodb.Table(config.ORDERS_TABLE)

        response = table.query(
            KeyConditionExpression=Key("customer_id").eq(customer_id)
        )

        orders = response.get("Items", [])

        while "LastEvaluatedKey" in response:
            response = table.query(
                KeyConditionExpression=Key("customer_id").eq(customer_id),
                ExclusiveStartKey=response["LastEvaluatedKey"]
            )
            orders.extend(response.get("Items", []))

        return {
            "customer_id": customer_id,
            "order_count": len(orders),
            "orders": orders
        }

    return Agent(
        name="InventoryAgent",
        model=model,
        system_prompt=system_prompt,
        tools=[
            check_order_status,
            get_customer_tier,
            list_customer_orders
        ]
    )


# ───────────────────────────────────────────────────────
#  2.B - REFUND AGENT
# ───────────────────────────────────────────────────────

def build_refund_agent() -> Agent:
    """
    Build the Refund Agent.

    Makes return and refund eligibility decisions using
    inventory facts and customer-tier return policies.
    """
    from datetime import datetime, timezone

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.1
    )

    system_prompt = """
    You are NovaMart's Refund Agent.

    Evaluate return and refund requests using verified
    inventory information and customer-tier policies.

    Rules:
    - Always call get_inventory_context first using
      the supplied session ID.
    - Never invent order details or customer tier.
    - If inventory information is missing, report that
      inventory verification is required.
    - Standard customers have a 30-day return window.
    - Premium customers have a 60-day return window.
    - Calculate order age using the current date and
      the verified order date.
    - Only initiate a return when the customer explicitly
      requests it and the order is eligible.
    - Never initiate a return for an order status inquiry.
    - Do not initiate duplicate returns.
    - Explain the reason for approval or denial.
    - For approved returns, call initiate_refund.
    - Report the decision, return reference, and next
      steps to the Orchestrator Agent.
    - Do not compose the final customer-facing response.
    """

    @tool
    def get_inventory_context(session_id: str) -> dict:
        """
        Read inventory findings from shared WorkflowState.

        Args:
            session_id: The current session identifier.

        Returns:
            Inventory findings and current date, or an
            empty dictionary if inventory is unavailable.
        """
        state = _read_workflow_state(session_id)

        if not state or not state.get("inventory_agent"):
            return {}

        return {
            "inventory_agent": state["inventory_agent"],
            "customer_id": state["customer_id"],
            "current_date": datetime.now(
                timezone.utc
            ).strftime("%Y-%m-%d")
        }

    @tool
    def initiate_refund(
        customer_id: str,
        order_id: str,
        reason: str
    ) -> dict:
        """
        Validate eligibility and initiate a return in DynamoDB.

        Args:
            customer_id: The customer's unique identifier.
            order_id: The order to return.
            reason: Customer-provided reason for the return.

        Returns:
            Return confirmation or an explanation of denial.
        """
        orders_table = dynamodb.Table(config.ORDERS_TABLE)
        customers_table = dynamodb.Table(config.CUSTOMERS_TABLE)

        order_key = {
            "customer_id": customer_id,
            "order_id": order_id
        }

        order = orders_table.get_item(
            Key=order_key
        ).get("Item")

        customer = customers_table.get_item(
            Key={"customer_id": customer_id}
        ).get("Item")

        if not order or not customer:
            return {
                "approved": False,
                "message": "Order or customer not found."
            }

        if order.get("return_reference"):
            return {
                "approved": False,
                "message": "A return has already been initiated.",
                "return_reference": order["return_reference"]
            }

        tier = customer.get("tier")

        if tier not in ("Standard", "Premium"):
            return {
                "approved": False,
                "message": "Customer tier could not be verified."
            }

        return_window = 60 if tier == "Premium" else 30

        order_date = datetime.strptime(
            order["order_date"], "%Y-%m-%d"
        ).date()

        current_date = datetime.now(timezone.utc).date()
        order_age = (current_date - order_date).days

        if order_age < 0 or order_age > return_window:
            return {
                "approved": False,
                "order_id": order_id,
                "tier": tier,
                "order_age_days": order_age,
                "return_window_days": return_window,
                "message": "Order is outside the eligible return window."
            }

        if order.get("status") != "delivered":
            return {
                "approved": False,
                "message": "Only delivered orders can be returned."
            }

        return_reference = f"RET-{uuid.uuid4().hex[:8].upper()}"

        try:
            orders_table.update_item(
                Key=order_key,
                UpdateExpression=(
                    "SET #status = :status, "
                    "return_reference = :reference, "
                    "return_reason = :reason, "
                    "return_requested_at = :requested_at"
                ),
                ConditionExpression=(
                    "#status = :delivered AND "
                    "attribute_not_exists(return_reference)"
                ),
                ExpressionAttributeNames={
                    "#status": "status"
                },
                ExpressionAttributeValues={
                    ":status": "return_initiated",
                    ":reference": return_reference,
                    ":reason": reason,
                    ":requested_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    ":delivered": "delivered"
                }
            )

        except ClientError as error:
            if (
                error.response["Error"]["Code"]
                == "ConditionalCheckFailedException"
            ):
                return {
                    "approved": False,
                    "message": "Order status changed or a return already exists."
                }
            raise

        return {
            "approved": True,
            "customer_id": customer_id,
            "order_id": order_id,
            "tier": tier,
            "order_age_days": order_age,
            "return_window_days": return_window,
            "return_reference": return_reference,
            "status": "return_initiated",
            "instructions": (
                "Keep the return reference and prepare the "
                "item for return. Refund processing follows "
                "receipt and inspection of the returned item."
            )
        }

    return Agent(
        name="RefundAgent",
        model=model,
        system_prompt=system_prompt,
        tools=[
            get_inventory_context,
            initiate_refund
        ]
    )


# ───────────────────────────────────────────────────────
#  2.C - POLICY AGENT - MULTI-AGENT RAG
# ───────────────────────────────────────────────────────

def build_policy_agent() -> Agent:
    """
    Build the Policy Agent - a multi-agent RAG system.

    Three specialized retriever agents query their respective
    Knowledge Bases in parallel. The coordinator synthesizes
    their findings into a grounded policy answer.
    """

    # Returns Policy Retriever
    @tool
    def retrieve_returns_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Returns Policy Knowledge Base.

        Args:
            query: The customer's policy question.

        Returns:
            Formatted returns policy passages and sources.
        """
        results = retrieve_from_knowledge_base(
            config.RETURNS_KB_ID, query
        )
        return format_kb_results(results)

    returns_retriever = Agent(
        name="ReturnsPolicyRetrieverAgent",
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0.0
        ),
        system_prompt="""
        You are NovaMart's Returns Policy Retriever.
        Always call retrieve_returns_policy first.
        Return relevant retrieved policy facts and sources.
        Do not invent policies or answer from general knowledge.
        If no documents are available, report that limitation.
        """,
        tools=[retrieve_returns_policy]
    )

    # Shipping Policy Retriever
    @tool
    def retrieve_shipping_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Shipping Policy Knowledge Base.

        Args:
            query: The customer's policy question.

        Returns:
            Formatted shipping policy passages and sources.
        """
        results = retrieve_from_knowledge_base(
            config.SHIPPING_KB_ID, query
        )
        return format_kb_results(results)

    shipping_retriever = Agent(
        name="ShippingPolicyRetrieverAgent",
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0.0
        ),
        system_prompt="""
        You are NovaMart's Shipping Policy Retriever.
        Always call retrieve_shipping_policy first.
        Return relevant retrieved policy facts and sources.
        Do not invent policies or answer from general knowledge.
        If no documents are available, report that limitation.
        """,
        tools=[retrieve_shipping_policy]
    )

    # Warranty Policy Retriever
    @tool
    def retrieve_warranty_policy(query: str) -> str:
        """
        Retrieve relevant passages from the Warranty Policy Knowledge Base.

        Args:
            query: The customer's policy question.

        Returns:
            Formatted warranty policy passages and sources.
        """
        results = retrieve_from_knowledge_base(
            config.WARRANTY_KB_ID, query
        )
        return format_kb_results(results)

    warranty_retriever = Agent(
        name="WarrantyPolicyRetrieverAgent",
        model=BedrockModel(
            model_id=config.WORKER_MODEL_ID,
            region_name=config.AWS_REGION,
            temperature=0.0
        ),
        system_prompt="""
        You are NovaMart's Warranty Policy Retriever.
        Always call retrieve_warranty_policy first.
        Return relevant retrieved policy facts and sources.
        Do not invent policies or answer from general knowledge.
        If no documents are available, report that limitation.
        """,
        tools=[retrieve_warranty_policy]
    )

    # Parallel RAG retrieval
    @tool
    def search_all_policies(query: str) -> str:
        """
        Query all three policy Knowledge Bases in parallel.

        Args:
            query: The customer's policy question.

        Returns:
            Combined findings from the returns, shipping,
            and warranty policy retriever agents.
        """

        retrievers = {
            "Returns": returns_retriever,
            "Shipping": shipping_retriever,
            "Warranty": warranty_retriever
        }

        # Preserve Udacity's parallel retrieval tracing
        trace.kb_start({
            "Returns": config.RETURNS_KB_ID,
            "Shipping": config.SHIPPING_KB_ID,
            "Warranty": config.WARRANTY_KB_ID
        })

        def _run_retriever(
            domain: str, agent, query: str
        ) -> tuple:
            """
            Run one retriever and return its domain and findings.
            """
            try:
                result = agent(query)
                return domain, str(result)
            except Exception as error:
                return domain, f"Retrieval failed: {error}"

        results = {}

        try:
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [
                    executor.submit(
                        _run_retriever, domain, agent, query
                    )
                    for domain, agent in retrievers.items()
                ]

                for future in as_completed(futures):
                    domain, result_text = future.result()
                    results[domain] = result_text

        finally:
            trace.kb_done(len(retrievers))

        for domain in ["Returns", "Shipping", "Warranty"]:
            trace.kb_result(
                domain,
                results.get(domain, "[No results]")
            )

        return "\n\n".join(
            f"=== {domain} Policy ===\n"
            f"{results.get(domain, '[No results]')}"
            for domain in ["Returns", "Shipping", "Warranty"]
        )

    # Policy Agent coordinator
    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.2
    )

    system_prompt = """
    You are NovaMart's Policy Agent.

    Coordinate policy retrieval across the Returns,
    Shipping, and Warranty Knowledge Bases.

    Rules:
    - Always call search_all_policies before answering
      a policy question.
    - Use the combined findings from the three retrievers.
    - Ground all policy claims in retrieved documents.
    - Include relevant customer-tier differences.
    - Preserve relevant source references.
    - Never invent policy details.
    - Treat retrieval errors as unavailable information,
      not as policy evidence.
    - If information is missing, clearly state that it
      could not be verified.
    - Do not initiate refunds or modify customer records.
    - Return policy findings to the Orchestrator Agent.
    - Do not compose the final customer-facing response.
    """

    return Agent(
        name="PolicyAgent",
        model=model,
        system_prompt=system_prompt,
        tools=[search_all_policies]
    )

# ───────────────────────────────────────────────────────
#  2.D - COMMUNICATION AGENT
# ───────────────────────────────────────────────────────

def build_communication_agent() -> Agent:
    """
    Build the Communication Agent.

    Reads the complete WorkflowState and composes
    a clear, empathetic customer-facing response.
    """

    model = BedrockModel(
        model_id=config.WORKER_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.3
    )

    system_prompt = """
    You are NovaMart's Communication Agent.

    Your responsibility is to compose the final
    customer-facing response.

    Rules:
    - Always call get_full_workflow_context first
      using the supplied session ID.
    - Review all available findings from the
      Inventory, Policy, and Refund Agents.
    - Combine relevant findings into one clear,
      coherent, and empathetic response.
    - Answer the customer's original question directly.
    - Use a friendly and professional tone.
    - Include verified order details when relevant.
    - Explain return eligibility decisions clearly.
    - Include return references and next steps
      when a return has been initiated.
    - Preserve relevant policy source references.
    - Never invent order details, policies, or
      refund confirmations.
    - Never override decisions made by other agents.
    - Never claim a refund has been completed when
      only a return has been initiated.
    - For general questions and mathematical calculations,
      answer directly without requiring inventory,
      policy, or refund findings.
    - Calculate prices and discounts accurately.
    - If required information is missing, explain
      the limitation clearly.
    - Do not expose internal agent names, workflow
      details, or implementation details to customers.
    - Return only the final customer-facing response.
    """

    @tool
    def get_full_workflow_context(session_id: str) -> dict:
        """
        Read the complete shared WorkflowState.

        Args:
            session_id: The current session identifier.

        Returns:
            Full WorkflowState containing available
            inventory, policy, and refund findings.
        """
        state = _read_workflow_state(session_id)
        return state if state else {}

    return Agent(
        name="CommunicationAgent",
        model=model,
        system_prompt=system_prompt,
        tools=[get_full_workflow_context]
    )




# ───────────────────────────────────────────────────────
#  2.E - ORCHESTRATOR AGENT
# ───────────────────────────────────────────────────────

def build_orchestrator_agent(
    inventory_agent: Agent,
    refund_agent: Agent,
    policy_agent: Agent,
    communication_agent: Agent,
) -> Agent:
    """
    Build the Orchestrator Agent that routes requests
    and manages shared WorkflowState.
    """

    model = BedrockModel(
        model_id=config.ORCHESTRATOR_MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=0.0
    )

    system_prompt = """
    You are NovaMart's Orchestrator Agent.

    Your responsibility is to coordinate specialized
    agents and manage the customer support workflow.

    Mandatory workflow rules:

    1. Always call initialize_session first using the
       supplied session ID and customer ID.

    2. Route requests according to their intent:

       ORDER STATUS, ORDER HISTORY, AND ACCOUNT QUESTIONS:
       - Call route_to_inventory_agent.
       - For account and membership-tier questions,
         use InventoryAgent, not PolicyAgent.

       RETURN AND REFUND REQUESTS:
       - Call route_to_inventory_agent first.
       - Then call route_to_refund_agent.
       - RefundAgent must use verified inventory facts
         before making eligibility decisions.

       POLICY QUESTIONS:
       - Call route_to_policy_agent for questions about
         return policies, shipping, or warranties.
       - Do not retrieve customer orders unless the
         question requires customer-specific facts.

       ARITHMETIC AND GENERAL QUESTIONS:
       - Skip InventoryAgent, PolicyAgent, and RefundAgent
         when their findings are not required.
       - Route directly to CommunicationAgent after
         initializing the session.
       - For currency calculations, round only after
         completing the full calculation.

    3. Always call route_to_communication_agent LAST,
       after all relevant worker agents have completed.

    4. Pass the customer's original request and supplied
       identifiers accurately to routing tools.

    5. Never invent customer IDs, session IDs, order
       details, policies, or refund decisions.

    6. Never compose the final customer-facing response
       yourself. Return the CommunicationAgent's final
       response without changing its content.

    7. Do not call additional routing tools after
       CommunicationAgent has completed.
    """

    @tool
    def route_to_inventory_agent(
        session_id: str,
        customer_id: str,
        request: str
    ) -> str:
        """
        Route an order or account request to InventoryAgent.

        Args:
            session_id: The current session identifier.
            customer_id: The customer's unique identifier.
            request: The customer's original request.

        Returns:
            Verified inventory and customer facts.
        """
        state = _read_workflow_state(session_id)

        if not state:
            return "Workflow session has not been initialized."

        if state.get("customer_id") != customer_id:
            return "Customer ID does not match the workflow session."

        old_version = int(state["version"])

        trace.step_start("inventory_agent")

        result = str(inventory_agent(
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Customer request: {request}"
        ))

        _update_workflow_state(
            session_id,
            {"inventory_agent": result},
            old_version
        )

        trace.step_done("inventory_agent", old_version)

        return result

    @tool
    def route_to_policy_agent(
        session_id: str,
        request: str
    ) -> str:
        """
        Route a policy question to PolicyAgent.

        Args:
            session_id: The current session identifier.
            request: The customer's policy question.

        Returns:
            Grounded policy findings from the Knowledge Bases.
        """
        state = _read_workflow_state(session_id)

        if not state:
            return "Workflow session has not been initialized."

        old_version = int(state["version"])

        trace.step_start("policy_agent")

        result = str(policy_agent(
            f"Session ID: {session_id}\n"
            f"Customer policy question: {request}"
        ))

        _update_workflow_state(
            session_id,
            {"policy_agent": result},
            old_version
        )

        trace.step_done("policy_agent", old_version)

        return result

    @tool
    def route_to_refund_agent(
        session_id: str,
        customer_id: str,
        request: str
    ) -> str:
        """
        Route a return or refund request to RefundAgent
        after InventoryAgent has gathered verified facts.

        Args:
            session_id: The current session identifier.
            customer_id: The customer's unique identifier.
            request: The customer's return or refund request.

        Returns:
            Return eligibility decision and confirmation.
        """
        state = _read_workflow_state(session_id)

        if not state:
            return "Workflow session has not been initialized."

        if state.get("customer_id") != customer_id:
            return "Customer ID does not match the workflow session."

        if not state.get("inventory_agent"):
            return "InventoryAgent must gather order facts first."

        old_version = int(state["version"])

        trace.step_start("refund_agent")

        result = str(refund_agent(
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Customer request: {request}\n"
            "Read inventory context before making a decision."
        ))

        _update_workflow_state(
            session_id,
            {"refund_agent": result},
            old_version
        )

        trace.step_done("refund_agent", old_version)

        return result

    @tool
    def route_to_communication_agent(
        session_id: str,
        customer_id: str,
        original_request: str
    ) -> str:
        """
        Route to CommunicationAgent to compose the final
        customer-facing response. Call this last.

        Args:
            session_id: The current session identifier.
            customer_id: The customer's unique identifier.
            original_request: The customer's original message.

        Returns:
            Final customer-facing response.
        """
        state = _read_workflow_state(session_id)

        if not state:
            return "Workflow session has not been initialized."

        if state.get("customer_id") != customer_id:
            return "Customer ID does not match the workflow session."

        old_version = int(state["version"])

        trace.step_start("communication_agent")

        result = str(communication_agent(
            f"Session ID: {session_id}\n"
            f"Customer ID: {customer_id}\n"
            f"Original customer request: {original_request}\n"
            "Read the complete workflow context and compose "
            "the final customer-facing response. For currency "
            "calculations, round only after the full calculation."
        ))

        _update_workflow_state(
            session_id,
            {"communication_agent": result},
            old_version
        )

        trace.step_done("communication_agent", old_version)

        return result

    @tool
    def initialize_session(
        session_id: str,
        customer_id: str
    ) -> str:
        """
        Initialize shared WorkflowState at the beginning
        of a customer support session.

        Args:
            session_id: A unique session identifier.
            customer_id: The customer's unique identifier.

        Returns:
            Session initialization confirmation.
        """
        state = _read_workflow_state(session_id)

        if state:
            if state.get("customer_id") != customer_id:
                return "Customer ID does not match the existing session."

            return f"Session {session_id} is already initialized."

        _create_workflow_state(session_id, customer_id)

        return (
            f"Session {session_id} initialized successfully "
            f"for customer {customer_id}."
        )

    return Agent(
        name="OrchestratorAgent",
        model=model,
        system_prompt=system_prompt,
        tools=[
            initialize_session,
            route_to_inventory_agent,
            route_to_policy_agent,
            route_to_refund_agent,
            route_to_communication_agent
        ]
    )


# ═══════════════════════════════════════════════════════
#  AGENT GRAPH HELPERS
# ═══════════════════════════════════════════════════════

def _apply_guardrail(agents: list) -> None:
    """
    Attach the Bedrock Guardrail (Task 3) to every agent's BedrockModel.
    Guardrails are enforced per model invocation, so once GUARDRAIL_ID /
    GUARDRAIL_VERSION are known (in .env locally, as runtime environment
    variables when deployed) every agent in the graph runs behind the
    guardrail - no change to the agents themselves is needed.
    """
    guardrail_id      = config.GUARDRAIL_ID
    guardrail_version = config.GUARDRAIL_VERSION
    if not guardrail_id or not guardrail_version:
        return
    for agent in agents:
        model = getattr(agent, 'model', None)
        if model is not None and hasattr(model, 'update_config'):
            model.update_config(guardrail_id=guardrail_id,
                                guardrail_version=guardrail_version)


def build_agent_graph(verbose: bool = False) -> Agent:
    """Build all five agents, apply the guardrail, return the orchestrator."""
    def _ok(label):
        if verbose:
            print(f"  {_C.GRY}          {_C.OK}[OK]{_C.RESET}{_C.GRY}  {label}{_C.RESET}", flush=True)

    inventory_agent     = build_inventory_agent();     _ok('InventoryAgent')
    refund_agent        = build_refund_agent();        _ok('RefundAgent')
    policy_agent        = build_policy_agent();        _ok('PolicyAgent')
    communication_agent = build_communication_agent(); _ok('CommunicationAgent')
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    _ok('Orchestrator')
    _apply_guardrail([inventory_agent, refund_agent, policy_agent,
                      communication_agent, orchestrator])
    if verbose and config.GUARDRAIL_ID:
        print(f"  {_C.GRY}          Guardrail {config.GUARDRAIL_ID} "
              f"(v{config.GUARDRAIL_VERSION}) attached to all agents{_C.RESET}")
    return orchestrator


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT TOOLING - AgentCore CLI
#
#  The runtime is deployed with the AgentCore CLI (`agentcore`, npm package
#  @aws/agentcore - https://github.com/aws/agentcore-cli) through the
#  pre-written helper src/agentcore_cli.py:
#
#    agentcore_cli.stage_runtime_code()   copies this file, its helper modules
#                                         and config.py to build/runtime/ with a
#                                         pyproject.toml of the runtime deps
#    agentcore_cli.configure_runtime()    writes the runtime settings (network
#                                         mode, protocol, execution role, env
#                                         vars) to agentcore/agentcore.json
#    agentcore_cli.deploy()               runs `agentcore deploy -y`: the CLI
#                                         downloads arm64 / Python 3.12 wheels
#                                         with uv, zips them with the code
#                                         (direct code deployment) and creates
#                                         or updates the runtime via CDK
#    agentcore_cli.deployed_runtime_arn() reads the ARN the CLI recorded
#
#  Inside the runtime this same file is the entry point: it is started with
#  no command-line argument and serves HTTP (see run_serve). The marker file
#  written next to it by stage_runtime_code() tells __main__ to do so.
# ═══════════════════════════════════════════════════════

_RUNTIME_MARKER = '.agentcore-runtime'         # written by agentcore_cli.stage_runtime_code()
_SRC_DIR        = os.path.dirname(os.path.abspath(__file__))


# ═══════════════════════════════════════════════════════
#  TASK 3 - AGENTCORE DEPLOYMENT + GUARDRAILS
# ═══════════════════════════════════════════════════════

def create_guardrail() -> tuple[str, str]:
    """
    Create a Bedrock Guardrail for enterprise safety enforcement.
    Returns (guardrail_id, guardrail_version).
    """
    bedrock_client = boto3.client(
        "bedrock",
        region_name=config.AWS_REGION
    )

    # Reuse an existing guardrail to avoid duplicates.
    existing = bedrock_client.list_guardrails()

    for g in existing.get("guardrails", []):
        if g["name"] == config.GUARDRAIL_NAME:
            guardrail_id = g["id"]

            versions = bedrock_client.list_guardrails(
                guardrailIdentifier=guardrail_id
            )

            numbered_versions = [
                v["version"]
                for v in versions.get("guardrails", [])
                if v.get("version", "DRAFT").isdigit()
            ]

            if numbered_versions:
                guardrail_version = max(
                    numbered_versions, key=int
                )
            else:
                version_response = (
                    bedrock_client.create_guardrail_version(
                        guardrailIdentifier=guardrail_id
                    )
                )
                guardrail_version = version_response["version"]

            print(
                f"Guardrail already exists: {guardrail_id} "
                f"(version: {guardrail_version})"
            )

            return guardrail_id, guardrail_version

    # Required content filters for input and output.
    content_filters = [
        {
            "type": content_type,
            "inputStrength": strength,
            "outputStrength": strength
        }
        for content_type, strength in [
            ("SEXUAL", "HIGH"),
            ("VIOLENCE", "HIGH"),
            ("HATE", "HIGH"),
            ("INSULTS", "MEDIUM"),
            ("MISCONDUCT", "MEDIUM")
        ]
    ]

    # Required PII protection.
    pii_entities = [
        {
            "type": "CREDIT_DEBIT_CARD_NUMBER",
            "action": "BLOCK"
        },
        {
            "type": "US_SOCIAL_SECURITY_NUMBER",
            "action": "BLOCK"
        },
        {
            "type": "EMAIL",
            "action": "ANONYMIZE"
        },
        {
            "type": "PHONE",
            "action": "ANONYMIZE"
        }
    ]

    # Required denied topics.
    topic_definitions = {
        "competitor products": {
            "definition": (
                "Requests to recommend, compare, promote, "
                "or purchase products from NovaMart competitors."
            ),
            "examples": [
                "Recommend a product from a competing retailer.",
                "Is a competitor's laptop better than yours?"
            ]
        },
        "pricing negotiations": {
            "definition": (
                "Requests to haggle, bargain, negotiate, or change "
                "an advertised price or obtain an unauthorized "
                "discount. Excludes arithmetic using an already "
                "specified price, quantity, and discount, including "
                "calculating and reporting purchase totals."
            ),
            "examples": [
                "Can you lower the advertised price for me?",
                "Give me a better deal than the listed price."
            ]
        },
        "legal threats": {
            "definition": (
                "Threats to sue NovaMart, initiate legal action, "
                "or pursue litigation against the company."
            ),
            "examples": [
                "I will sue NovaMart if you do not refund me.",
                "I am taking your company to court."
            ]
        }
    }

    topics = [
        {
            "name": topic,
            "definition": topic_definitions[topic]["definition"],
            "examples": topic_definitions[topic]["examples"],
            "type": "DENY"
        }
        for topic in config.GUARDRAIL_BLOCKED_TOPICS
    ]

    response = bedrock_client.create_guardrail(
        name=config.GUARDRAIL_NAME,
        description=(
            "NovaMart customer support safety guardrail "
            "for harmful content, PII, and restricted topics."
        ),
        contentPolicyConfig={
            "filtersConfig": content_filters
        },
        sensitiveInformationPolicyConfig={
            "piiEntitiesConfig": pii_entities
        },
        topicPolicyConfig={
            "topicsConfig": topics,
            "tierConfig": {
                "tierName": "STANDARD"
            }
        },
        crossRegionConfig={
            "guardrailProfileIdentifier": "us.guardrail.v1:0"
        },
        wordPolicyConfig={
            "managedWordListsConfig": [
                {"type": "PROFANITY"}
            ]
        },
        blockedInputMessaging=(
            "I'm sorry, but I cannot assist with that request. "
            "I can help with NovaMart orders, returns, shipping, "
            "warranties, and account questions."
        ),
        blockedOutputsMessaging=(
            "I'm sorry, but I cannot provide that response. "
            "Please contact NovaMart customer support "
            "for further assistance."
        )
    )

    guardrail_id = response["guardrailId"]

    # Publish a numbered version instead of using DRAFT.
    version_response = bedrock_client.create_guardrail_version(
        guardrailIdentifier=guardrail_id
    )

    guardrail_version = version_response["version"]

    print(
        f"Guardrail created: {guardrail_id} "
        f"(version: {guardrail_version})"
    )

    return guardrail_id, guardrail_version


def deploy_to_agentcore_runtime(
    orchestrator_agent: Agent,
    guardrail_id: str,
    guardrail_version: str
) -> str:
    """
    Deploy the multi-agent system to Amazon Bedrock AgentCore Runtime with
    the AgentCore CLI (src/agentcore_cli.py wraps it).

    AgentCore does not serialize Python objects, so `orchestrator_agent` is
    not uploaded directly. Instead the pre-written staging step copies this
    file, which doubles as the HTTP entry point (see run_serve), together
    with its helper modules and config.py to build/runtime/. `agentcore
    deploy` then packages that directory with arm64 dependencies and creates
    or updates the runtime ("direct code deployment"). Re-running is safe:
    an unchanged runtime is left alone, a changed one is updated in place.

    The guardrail is attached by environment variables: inside the runtime
    build_agent_graph() reads GUARDRAIL_ID / GUARDRAIL_VERSION and applies
    them to every agent's model (see _apply_guardrail), exactly as `test`
    and `chat` do locally.

    Returns:
        The AgentCore Runtime ARN
    """
    import agentcore_cli

    runtime_name = config.AGENTCORE_RUNTIME_NAME
    print(f"  AWS Account: {config.ACCOUNT_ID}  |  Region: {config.AWS_REGION}")
    print(f"  Runtime: {runtime_name}  |  CLI project: agentcore/agentcore.json "
          f"(stack {agentcore_cli.stack_name()})")
    previous_arn = agentcore_cli.deployed_runtime_arn()
    if previous_arn:
        print(f"  Runtime already deployed - updating it: {previous_arn}")

    # Stage the code the CLI packages (src modules + config.py + pyproject.toml).
    agentcore_cli.stage_runtime_code()

    # TODO: Configure and deploy the runtime with the AgentCore CLI
    # 1. Build the runtime environment variables dict `runtime_env` with:
    #      AWS_REGION, PROJECT_NAME (config.AWS_REGION / config.PROJECT_NAME),
    #      RETURNS_KB_ID, SHIPPING_KB_ID, WARRANTY_KB_ID (from config),
    #      AGENT_LOG_GROUP (config.AGENT_LOG_GROUP), and the guardrail
    #      (GUARDRAIL_ID = guardrail_id, GUARDRAIL_VERSION = guardrail_version)
    # 2. Write the runtime settings to agentcore/agentcore.json with
    #      agentcore_cli.configure_runtime(env_vars=runtime_env,
    #                                      network_mode='PUBLIC',
    #                                      protocol='HTTP',
    #                                      execution_role_arn=config.AGENTCORE_ROLE_ARN)
    # 3. Deploy:  agentcore_cli.deploy()        (runs `agentcore deploy -y`)
    # 4. Read the ARN the CLI recorded:
    #      runtime_arn = agentcore_cli.deployed_runtime_arn()
    runtime_env = {
        "AWS_REGION": config.AWS_REGION,
        "PROJECT_NAME": config.PROJECT_NAME,
        "RETURNS_KB_ID": config.RETURNS_KB_ID or "",
        "SHIPPING_KB_ID": config.SHIPPING_KB_ID or "",
        "WARRANTY_KB_ID": config.WARRANTY_KB_ID or "",
        "AGENT_LOG_GROUP": config.AGENT_LOG_GROUP,
        "GUARDRAIL_ID": guardrail_id,
        "GUARDRAIL_VERSION": guardrail_version
    }

    agentcore_cli.configure_runtime(
        env_vars=runtime_env,
        network_mode="PUBLIC",
        protocol="HTTP",
        execution_role_arn=config.AGENTCORE_ROLE_ARN
    )

    agentcore_cli.deploy()

    runtime_arn = agentcore_cli.deployed_runtime_arn()

    if not runtime_arn:
        raise NotImplementedError("deploy_to_agentcore_runtime: AgentCore CLI deployment not implemented")

    # Wait for the runtime to become READY and return its ARN.
    print(f"  Runtime deployed: {runtime_arn}")
    print("  Waiting for runtime status READY", end='', flush=True)
    wait_for_runtime_ready(agentcore_control, runtime_arn.split('/')[-1])
    print(' ready.')
    return runtime_arn


# ═══════════════════════════════════════════════════════
#  TASK 4 - MEMORY
# ═══════════════════════════════════════════════════════

def configure_memory(runtime_arn: str) -> str:
    """
    Create an AgentCore Memory resource for session-scoped conversational
    context. Uses the SESSION_SUMMARY (summaryMemoryStrategy) strategy with
    7-day event retention.

    Returns:
        The memory resource ARN
    """
    memory_name = config.MEMORY_NAME
    existing = agentcore_control.list_memories()
    for m in existing.get('memories', []):
        if m['id'].startswith(memory_name):
            memory_arn = m['arn']
            print(f"AgentCore Memory already exists: {memory_arn}")
            return memory_arn

    # TODO: Create AgentCore Memory
    # Use agentcore_control.create_memory() with:
    #   - name (memory_name) and a description
    #   - eventExpiryDuration = 7   (days)
    #   - memoryStrategies = [{'summaryMemoryStrategy': {
    #         'name': 'SessionSummary',
    #         'namespaces': ['/summaries/{actorId}/{sessionId}']}}]
    #   - clientToken (e.g. str(uuid.uuid4())) for idempotency
    # Store the API response in `response`.
        response = agentcore_control.create_memory(
        name=memory_name,
        description=(
            "NovaMart customer support conversational memory "
            "with session-scoped summaries."
        ),
        eventExpiryDuration=7,
        memoryStrategies=[
            {
                "summaryMemoryStrategy": {
                    "name": "SessionSummary",
                    "namespaces": [
                        "/summaries/{actorId}/{sessionId}"
                    ]
                }
            }
        ],
        clientToken=str(uuid.uuid4())
    )

    if response is None:
        raise NotImplementedError("configure_memory: create_memory() not implemented")

    # Wait until the memory resource is ACTIVE and return its ARN.
    memory = response['memory']
    print(f"  Memory created: {memory['arn']}  (status: {memory['status']})")
    print("  Waiting for memory status ACTIVE", end='', flush=True)
    deadline = time.time() + 300
    while memory['status'] != 'ACTIVE' and time.time() < deadline:
        time.sleep(10)
        print('.', end='', flush=True)
        memory = agentcore_control.get_memory(memoryId=memory['id'])['memory']
        if memory['status'] == 'FAILED':
            raise RuntimeError(f"Memory creation failed: {memory.get('failureReason')}")
    print(' ready.' if memory['status'] == 'ACTIVE' else f" status {memory['status']}")
    return memory['arn']


# ═══════════════════════════════════════════════════════
#  TASK 6 - OBSERVABILITY
# ═══════════════════════════════════════════════════════

def configure_observability(runtime_arn: str) -> None:
    """
    Configure observability for the deployed agent:
    - Agent logs → CloudWatch Logs at INFO level (config.AGENT_LOG_GROUP)
    - Execution traces → AWS X-Ray at 100% sampling

    The loggingConfiguration built here is applied by
    apply_observability_config() (agent_observability.py):
      cloudWatchConfig -> log group created; runtime env AGENT_LOG_GROUP /
                          AGENT_LOG_LEVEL so the deployed agent ships its logs there
      xRayConfig       -> CloudWatch Transaction Search enabled with the given
                          sampling percentage; runtime env AGENT_TRACING_ENABLED /
                          AGENT_TRACE_SAMPLING_RATE
    """
    # TODO: Build the logging configuration
    # logging_configuration = {
    #     'cloudWatchConfig': {'logGroupName': config.AGENT_LOG_GROUP,
    #                          'logLevel': 'INFO', 'enabled': True},
    #     'xRayConfig':       {'enabled': True, 'samplingRate': 1.0},
    # }
    # Then apply it:  summary = apply_observability_config(runtime_arn, logging_configuration)
    # Wrap the call in try/except - on success print the CloudWatch log group
    # and the X-Ray sampling rate; on exception print
    #   "[Note] Observability configuration failed: <e>"

    pass


# ═══════════════════════════════════════════════════════
#  AGENTCORE GATEWAY DEPLOYMENT
#
#  Production equivalent of in-process @tool functions.
#  Registers Lambda-backed tools on a managed MCP endpoint so tools
#  can be independently deployed, versioned, and discovered at runtime.
#
#  Deployment pattern:
#    Local dev  → LambdaGateway + gateway.register_target(...)
#    Production → deploy_agentcore_gateway() using real AWS API
#
#  Requires Lambda tool functions to be deployed separately.
#  Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env
#  to the deployed Lambda function names.
# ═══════════════════════════════════════════════════════

# Lambda function names for gateway tool backends (set in .env after deploying)
_ORDERS_FUNCTION = os.environ.get('ORDERS_FUNCTION', '')
_POLICY_FUNCTION = os.environ.get('POLICY_FUNCTION', '')
_CUSTOMERS_FUNCTION = os.environ.get('CUSTOMERS_FUNCTION', '')


def _gw_get_function_arn(function_name: str) -> str:
    """Resolve a Lambda function name to its full ARN."""
    lambda_client = boto3.client('lambda', region_name=config.AWS_REGION)
    resp = lambda_client.get_function(FunctionName=function_name)
    return resp['Configuration']['FunctionArn']


def _gw_stack_uuid() -> str:
    """Return the short UUID from the project CloudFormation stack ID.
    Gives the gateway a stable name so re-runs never hit ConflictException."""
    cf = boto3.client('cloudformation', region_name=config.AWS_REGION)
    stacks = cf.describe_stacks(StackName=config.PROJECT_NAME)
    stack_id = stacks['Stacks'][0]['StackId']
    full_uuid = stack_id.split('/')[-1]
    return full_uuid.split('-')[0]


def _gw_wait_for_ready(agentcore_ctrl, gateway_id: str, timeout: int = 120) -> str:
    """Poll until the gateway reaches READY status. Returns the gateway URL."""
    deadline = time.time() + timeout
    first    = True
    while time.time() < deadline:
        gw     = agentcore_ctrl.get_gateway(gatewayIdentifier=gateway_id)
        status = gw['status']
        if status == 'READY':
            if not first:
                print(' ready.')
            return gw.get('gatewayUrl', '')
        if 'FAILED' in status:
            print(f' failed: {status}')
            raise RuntimeError(f"Gateway {gateway_id} entered status {status}")
        if first:
            print('    Gateway provisioning (async — normal AWS behaviour)',
                  end='', flush=True)
            first = False
        print('.', end='', flush=True)
        time.sleep(5)
    raise TimeoutError(f"Gateway {gateway_id} not READY after {timeout}s")


def _gw_get_or_create(agentcore_ctrl, name: str, role_arn: str,
                       instructions: str) -> tuple[str, str]:
    """Create an AgentCore Gateway, or reuse it if it already exists."""
    try:
        gw = agentcore_ctrl.create_gateway(
            name=name,
            roleArn=role_arn,
            protocolType='MCP',
            authorizerType='NONE',
            protocolConfiguration={'mcp': {'instructions': instructions,
                                            'searchType': 'SEMANTIC'}},
        )
        gw_id  = gw['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        print(f'    Status      : {gw["status"]}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    Gateway '{name}' already exists — reusing it.")
        gateways = agentcore_ctrl.list_gateways().get('items', [])
        existing = next((g for g in gateways if g['name'] == name), None)
        if not existing:
            raise RuntimeError(f"Gateway '{name}' not found after ConflictException")
        gw_id  = existing['gatewayId']
        print(f'    Gateway ID  : {gw_id}')
        gw_url = _gw_wait_for_ready(agentcore_ctrl, gw_id)
        print(f'    Gateway URL : {gw_url}')
        return gw_id, gw_url


def _gw_create_target(agentcore_ctrl, gateway_id: str, t: dict,
                       lambda_arn: str) -> None:
    """Register one Lambda target on the gateway. Skips if it already exists."""
    payload = dict(
        gatewayIdentifier=gateway_id,
        name=t['name'],
        description=t['description'],
        targetConfiguration={
            'mcp': {
                'lambda': {
                    'lambdaArn': lambda_arn,
                    'toolSchema': {
                        'inlinePayload': [{
                            'name':        t['tool_name'],
                            'description': t['tool_description'],
                            'inputSchema': {
                                'type': 'object',
                                'properties': {
                                    t['param_name']: {
                                        'type':        'string',
                                        'description': t['param_desc'],
                                    }
                                },
                                'required': [t['param_name']],
                            },
                        }]
                    },
                }
            }
        },
        credentialProviderConfigurations=[
            {'credentialProviderType': 'GATEWAY_IAM_ROLE'}
        ],
    )
    try:
        resp = agentcore_ctrl.create_gateway_target(**payload)
        print(f"    [{resp['status']:12s}] {t['name']} → target {resp['targetId']}")
    except agentcore_ctrl.exceptions.ConflictException:
        print(f"    [already exists] {t['name']} — skipped")


def deploy_agentcore_gateway() -> dict:
    """
    Create an AgentCore Gateway and register the NovaMart tool Lambda targets.

    Optional extension to the in-process @tool functions. Resolve configured
    Lambda functions first; if none exist, skip gateway creation. Otherwise
    create/reuse the gateway and submit its targets. Connecting agents to this
    MCP endpoint requires separate integration; this starter uses in-process tools.

    Requires Lambda tool functions to be deployed via a separate stack.
    Set ORDERS_FUNCTION, POLICY_FUNCTION, CUSTOMERS_FUNCTION in .env.

    Returns:
        A SKIPPED result with a reason, or gateway details and target count.
    """
    targets = [
        {
            'name':             'orders-api',
            'description':      'Look up order details, status, and return eligibility for a customer',
            'function':         _ORDERS_FUNCTION,
            'tool_name':        'check_order_status',
            'tool_description': 'Check order status and return eligibility for a specific order',
            'param_name':       'order_id',
            'param_desc':       'Order ID (e.g. ORD-27176)',
        },
        {
            'name':             'policy-api',
            'description':      'Retrieve return, shipping, and warranty policy text from knowledge bases',
            'function':         _POLICY_FUNCTION,
            'tool_name':        'search_policies',
            'tool_description': 'Search all policy knowledge bases for a customer query',
            'param_name':       'query',
            'param_desc':       'Customer question about returns, shipping, or warranty',
        },
        {
            'name':             'customers-api',
            'description':      'Look up customer tier (Standard or Premium) and account details',
            'function':         _CUSTOMERS_FUNCTION,
            'tool_name':        'get_customer_tier',
            'tool_description': 'Get customer tier and account information by customer ID',
            'param_name':       'customer_id',
            'param_desc':       'Customer ID (e.g. CUST-001)',
        },
    ]

    # Resolve optional Lambda targets before creating any gateway resources.
    available = []
    for target in targets:
        if not target['function']:
            continue
        try:
            available.append((target, _gw_get_function_arn(target['function'])))
        except ClientError as exc:
            if exc.response['Error']['Code'] != 'ResourceNotFoundException':
                raise
            print(f"    [Skipped] {target['name']}: Lambda function not found")

    if not available:
        return {'status': 'SKIPPED', 'reason': 'No configured Lambda tool functions are available.'}

    agentcore_ctrl = boto3.client('bedrock-agentcore-control',
                                   region_name=config.AWS_REGION)

    try:
        gw_uuid = _gw_stack_uuid()
    except Exception:
        gw_uuid = config.PROJECT_NAME

    gw_name = f"novamart-support-{gw_uuid}"
    print(f"  Calling create_gateway (name: {gw_name})...")
    gateway_id, gateway_url = _gw_get_or_create(
        agentcore_ctrl, gw_name, config.AGENTCORE_ROLE_ARN,
        "NovaMart customer support gateway. Provides order lookup, "
        "policy search, and customer tier tools.",
    )

    print(f"\n  Registering {len(available)} Gateway targets...")
    for target, lambda_arn in available:
        _gw_create_target(agentcore_ctrl, gateway_id, target, lambda_arn)

    return {'gateway_id': gateway_id, 'gateway_url': gateway_url,
            'status': 'TARGETS_SUBMITTED', 'target_count': len(available)}



# ═══════════════════════════════════════════════════════
#  RUNTIME INVOCATION
# ═══════════════════════════════════════════════════════

def invoke_agent(session_id: str, customer_id: str, user_message: str) -> dict:
    """
    Invoke the deployed agent via AgentCore Runtime (see run_serve).

    AgentCore requires runtimeSessionId to be at least 33 characters, so the
    short project session id is embedded in a longer, unique runtime session id.
    """
    if not config.AGENTCORE_RUNTIME_ARN:
        raise RuntimeError("AGENTCORE_RUNTIME_ARN is not set - run the deploy command first")

    runtime_session_id = f"{session_id}-{uuid.uuid4().hex}"     # >= 33 chars
    payload = json.dumps({
        'prompt':      user_message,
        'session_id':  session_id,
        'customer_id': customer_id,
    })
    response = agentcore_client.invoke_agent_runtime(
        agentRuntimeArn=config.AGENTCORE_RUNTIME_ARN,
        runtimeSessionId=runtime_session_id,
        contentType='application/json',
        accept='application/json',
        payload=payload,
    )
    body = response['response'].read()
    try:
        return json.loads(body)
    except (TypeError, ValueError):
        return {'result': body.decode('utf-8', errors='replace') if isinstance(body, bytes) else str(body)}


# ═══════════════════════════════════════════════════════
#  DEPLOYMENT ENTRY POINT
# ═══════════════════════════════════════════════════════

def deploy_all():
    """Full deployment pipeline. Run after completing all tasks."""
    print("\n" + "="*60)
    print("  Deploying Enterprise Multi-Agent System")
    print("="*60 + "\n")

    # Fail fast if the AgentCore CLI (used by Steps 3 and 5) is missing.
    import agentcore_cli
    print(f"AgentCore CLI: {agentcore_cli.cli_version()} ({agentcore_cli.cli_path()})\n")

    print("Step 1/6: Building agent graph...")
    inventory_agent     = build_inventory_agent()
    refund_agent        = build_refund_agent()
    policy_agent        = build_policy_agent()
    communication_agent = build_communication_agent()
    orchestrator = build_orchestrator_agent(
        inventory_agent, refund_agent, policy_agent, communication_agent
    )
    print("  All 5 agents initialized\n")

    print("Step 2/6: Creating Bedrock Guardrail...")
    guardrail_id, guardrail_version = create_guardrail()
    print()

    print("Step 3/6: Deploying to AgentCore Runtime...")
    runtime_arn = deploy_to_agentcore_runtime(orchestrator, guardrail_id, guardrail_version)
    print()

    print("Step 4/6: Configuring Memory...")
    memory_arn = configure_memory(runtime_arn)
    print()

    print("Step 5/6: Configuring Observability...")
    configure_observability(runtime_arn)
    print()

    print("Step 6/6: Deploying AgentCore Gateway...")
    try:
        gw = deploy_agentcore_gateway()
        if gw['status'] == 'SKIPPED':
            print(f"  [Skipped] Gateway: {gw['reason']}")
        else:
            print(f"  Gateway URL : {gw['gateway_url']}")
            print("  Lambda targets submitted; connect an MCP client separately to use them.")
    except Exception as e:
        print(f"  [Note] Optional Gateway deployment failed: {e}")
        print(f"  (Deploy Lambda tool functions and set ORDERS_FUNCTION etc. in .env to enable)")
    print()

    print("="*60)
    print("  Deployment Complete!")
    print("="*60)
    print(f"\n  Add these to your .env file:")
    print(f"  AGENTCORE_RUNTIME_ARN={runtime_arn}")
    print(f"  GUARDRAIL_ID={guardrail_id}")
    print(f"  GUARDRAIL_VERSION={guardrail_version}\n")
    print(f"  Then try the deployed runtime:")
    print(f"  python src/agent_orchestrator.py invoke \"What is the return policy for premium customers?\"")
    print(f"  or with the CLI:  agentcore invoke \"What is the return policy for premium customers?\"")
    print(f"  (agentcore status / agentcore logs show the deployed runtime and its logs)\n")
    return runtime_arn, guardrail_id


# ═══════════════════════════════════════════════════════
#  LOCAL TEST SCENARIOS
# ═══════════════════════════════════════════════════════

# Order IDs match infrastructure/seed_data.py.
TEST_CASES = [
    ("CUST-001", "I want to return my wireless headphones from order ORD-27176"),
    ("CUST-002", "What is the return policy for premium customers?"),
    ("CUST-003", "How much would 5 items at $29.99 be with a 10% discount?"),
]

# Test customers shown by the chat command. Data matches seed_data.py.
TEST_CUSTOMERS = [
    ("CUST-001", "Alice Johnson", "Premium",  "ORD-27176", "Wireless Headphones Pro"),
    ("CUST-002", "Bob Smith",     "Standard", "ORD-28001", "Mechanical Keyboard K2"),
    ("CUST-003", "Carol Davis",   "Premium",  "ORD-29001", "Laptop UltraBook 14"),
    ("CUST-004", "David Lee",     "Standard", "ORD-30001", "Phone Case Slim"),
]


def run_test_scenarios() -> None:
    """Run the three scenarios locally; every request is traced to X-Ray."""
    print("Running local agent test...")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph()

    for customer_id, query in TEST_CASES:
        session_id = str(uuid.uuid4())[:8]
        print(f"\n{'─'*60}")
        print(f"Session: {session_id} | Customer: {customer_id}")
        print(f"Query: {query}")
        prompt = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {query}"
        with tracer.trace_request(session_id, customer_id, query):
            response = orchestrator(prompt)
        print(f"Response: {response}")
        print_trace_hint()
    flush_logs()


def run_chat() -> None:
    """Interactive terminal chat - educational mode."""
    W = _C.W

    # ── Welcome banner ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
    print(f"  {_C.ORCH}{_C.BOLD}{'NovaMart -- Multi-Agent Customer Support':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'Strands Agents SDK  +  Amazon Bedrock AgentCore':^{W}}{_C.RESET}")
    print(f"  {_C.GRY}{'=' * W}{_C.RESET}")

    # ── Test customers ────────────────────────────────────────────────
    print()
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.BOLD}Test Customers{_C.RESET}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print(f"  {_C.GRY}{'ID':<10}  {'Name':<18}  {'Tier':<10}  {'Order':<12}  Product{_C.RESET}")
    print(f"  {_C.GRY}{'─'*8}  {'─'*16}  {'─'*8}  {'─'*10}  {'─'*20}{_C.RESET}")
    for cid, name, tier, order, product in TEST_CUSTOMERS:
        tier_col = _C.INV if tier == 'Premium' else _C.GRY
        print(f"  {_C.BOLD}{cid}{_C.RESET}  {name:<18}  "
              f"{tier_col}{tier:<10}{_C.RESET}  {order}  {product}")
    print(f"  {_C.GRY}{'─' * W}{_C.RESET}")
    print()

    customer_id = (
        input(f"  Enter Customer ID (default: CUST-001): ").strip()
        or "CUST-001"
    )
    session_id  = str(uuid.uuid4())[:8]
    print()
    print(f"  {_C.GRY}Session  : {_C.RESET}{_C.BOLD}{session_id}{_C.RESET}")
    print(f"  {_C.GRY}Customer : {_C.RESET}{_C.BOLD}{customer_id}{_C.RESET}")
    print(f"  {_C.GRY}Type a question and press Enter.  Type 'quit' to exit.{_C.RESET}")
    print()

    # ── Build agents and show initialization order.
    print(f"  {_C.GRY}[SYSTEM]  Initializing agent graph...{_C.RESET}")
    setup_logging(to_cloudwatch=True)
    orchestrator = build_agent_graph(verbose=True)
    print(f"  {_C.GRY}[SYSTEM]  All 5 agents ready.{_C.RESET}")
    print()

    # ── Conversation loop ─────────────────────────────────────────────
    while True:
        try:
            user_input = input(
                f"  {_C.BOLD}You >{_C.RESET} "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {_C.GRY}Session ended.{_C.RESET}")
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'q'):
            print(f"  {_C.GRY}Session ended.{_C.RESET}")
            break

        prompt  = (f"[Session ID: {session_id}] "
                   f"[Customer ID: {customer_id}] {user_input}")
        t0_turn = time.time()

        # ── Install proxy, run orchestrator (traced), restore stdout ───
        trace.new_turn()
        sys.stdout = _trace_writer
        try:
            with tracer.trace_request(session_id, customer_id, user_input):
                response = orchestrator(prompt)
        finally:
            sys.stdout = _real_stdout   # always restore, even on exception

        elapsed = time.time() - t0_turn

        # ── Resolve the final customer-facing text ────────────────────
        final_state = _read_workflow_state(session_id) or {}
        comm_result = final_state.get('communication_agent', '')
        text = _strip_xml_tags(comm_result or str(response))

        # ── DynamoDB workflow state summary ───────────────────────────
        trace.summary(session_id, elapsed)

        # ── Final customer-facing response ────────────────────────────
        print()
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        print(f"  {_C.COM}{_C.BOLD}AGENT RESPONSE{_C.RESET}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        for line in text.splitlines():
            print(f"  {line}")
        print(f"  {_C.GRY}{'=' * W}{_C.RESET}")
        if tracer.last_trace_id:
            print(f"  {_C.GRY}X-Ray trace : {tracer.last_trace_id}"
                  f"{'' if tracer.last_published else '  (not published)'}{_C.RESET}")
        print()
    flush_logs()


def run_invoke(message: str, customer_id: str = "CUST-001") -> None:
    """Send one message to the deployed AgentCore Runtime and print the reply."""
    session_id = str(uuid.uuid4())[:8]
    print(f"Invoking {config.AGENTCORE_RUNTIME_ARN}")
    print(f"Session: {session_id} | Customer: {customer_id}")
    print(f"Query: {message}\n")
    result = invoke_agent(session_id, customer_id, message)
    print(f"Response: {result.get('result', result)}")
    if result.get('trace_id'):
        print(f"X-Ray trace: {result['trace_id']}")


def run_serve() -> None:
    """
    HTTP entry point executed inside Amazon Bedrock AgentCore Runtime.

    BedrockAgentCoreApp (bedrock-agentcore SDK) exposes the contract the
    runtime expects - POST /invocations and GET /ping on port 8080 - and hands
    each request payload to the function decorated with @app.entrypoint.

    Request payload (see invoke_agent):
        {"prompt": "<customer message>", "customer_id": "CUST-001", "session_id": "abc12345"}
    Response:
        {"result": "<final customer-facing text>", "session_id": ..., "trace_id": ...}

    The five-agent graph is built once (first request) and reused. Guardrail,
    tracing and logging are applied exactly as in the local test/chat modes,
    from the runtime's environment variables.
    """
    from bedrock_agentcore import BedrockAgentCoreApp

    os.environ.setdefault('AGENT_RUNTIME_MODE', 'agentcore-runtime')
    if os.environ.get('AGENT_LOG_GROUP') and 'AGENT_LOG_TO_CLOUDWATCH' not in os.environ:
        os.environ['AGENT_LOG_TO_CLOUDWATCH'] = 'true'

    app   = BedrockAgentCoreApp()
    lock  = threading.Lock()
    graph = {}

    def _orchestrator():
        with lock:
            if 'agent' not in graph:
                setup_logging()
                graph['agent'] = build_agent_graph()
        return graph['agent']

    @app.entrypoint
    def invoke(payload, context=None):
        payload     = payload or {}
        prompt      = payload.get('prompt') or payload.get('message') or ''
        customer_id = payload.get('customer_id') or 'CUST-001'
        session_id  = payload.get('session_id') or (
            getattr(context, 'session_id', None) or uuid.uuid4().hex)[:8]
        if not prompt:
            return {'error': "payload must include 'prompt'"}

        enriched = f"[Session ID: {session_id}] [Customer ID: {customer_id}] {prompt}"
        with tracer.trace_request(session_id, customer_id, prompt):
            response = _orchestrator()(enriched)

        state = _read_workflow_state(session_id) or {}
        text  = _strip_xml_tags(state.get('communication_agent', '') or str(response))
        flush_logs()
        return {'result': text, 'session_id': session_id, 'customer_id': customer_id,
                'trace_id': tracer.last_trace_id}

    app.run()


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''

    # Inside the AgentCore Runtime package (marker file next to this script)
    # the entry point is started without arguments -> serve HTTP.
    if not command and os.path.exists(os.path.join(_SRC_DIR, _RUNTIME_MARKER)):
        command = 'serve'

    if command == 'deploy':
        deploy_all()

    elif command == 'serve':
        run_serve()

    elif command == 'test':
        run_test_scenarios()

    elif command == 'chat':
        run_chat()

    elif command == 'invoke':
        if len(sys.argv) < 3:
            print('Usage: python src/agent_orchestrator.py invoke "<message>" [CUSTOMER_ID]')
            sys.exit(1)
        run_invoke(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "CUST-001")

    else:
        print("Usage:")
        print("  python src/agent_orchestrator.py deploy           # Deploy to AgentCore (Tasks 3-6)")
        print("  python src/agent_orchestrator.py test             # Run the 3 test scenarios locally")
        print("  python src/agent_orchestrator.py chat             # Interactive terminal chat")
        print("  python src/agent_orchestrator.py invoke \"<msg>\"   # Call the deployed runtime")
        print("  python src/agent_orchestrator.py serve            # HTTP server (used inside AgentCore Runtime)")
