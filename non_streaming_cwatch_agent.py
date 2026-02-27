"""
Cost Optimization Agent - Non-Streaming Version
AWS cost monitoring, analysis, and optimization agent with intelligent tool selection
"""

import asyncio
import logging
import os
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent, tool
from strands.models import BedrockModel
from tools.cost_explorer_tools import (
    get_cost_and_usage,
    get_cost_forecast,
    detect_cost_anomalies,
    get_service_costs,
)
from tools.budget_tools import get_all_budgets
from tools.cloudwatch_tools import get_log_streams, get_log_events

# Configuration - can be overridden via environment variables
MODEL_ID = os.getenv("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize the AgentCore Runtime App
app = BedrockAgentCoreApp()


@tool
def analyze_cost_anomalies(days: int = 7) -> str:
    """
    Detect unusual cost spikes or anomalies in AWS spending.

    Args:
        days: Number of days to analyze (default: 7)

    Returns:
        str: Detailed anomaly detection results
    """
    logger.info(f"Detecting cost anomalies for last {days} days...")
    return detect_cost_anomalies(days)


@tool
def get_budget_information() -> str:
    """
    Retrieve all AWS budgets and their current status.
    Shows budget limits, actual spend, and forecasted spend.

    Returns:
        str: Comprehensive budget status information
    """
    logger.info("Fetching budget status...")
    return get_all_budgets()


@tool
def forecast_future_costs(days_ahead: int = 30) -> str:
    """
    Predict future AWS costs using machine learning.

    Args:
        days_ahead: Number of days to forecast (default: 30)

    Returns:
        str: Cost forecast with confidence intervals
    """
    from datetime import datetime, timedelta

    logger.info(f"Generating cost forecast for next {days_ahead} days...")
    forecast_start = datetime.now().strftime("%Y-%m-%d")
    forecast_end = (datetime.now() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
    return get_cost_forecast(forecast_start, forecast_end)


@tool
def get_service_cost_breakdown(service_name: str = None, time_period: str = "LAST_30_DAYS") -> str:
    """
    Get detailed cost breakdown for AWS services.

    Args:
        service_name: Specific service name (e.g., "Amazon Bedrock", "Amazon EC2").
                     If None, returns all services.
        time_period: Time period to analyze (default: "LAST_30_DAYS")

    Returns:
        str: Service cost breakdown with totals
    """
    logger.info(f"Fetching costs for service: {service_name or 'all services'}...")
    if service_name:
        return get_service_costs(service_name, time_period)
    else:
        from datetime import datetime, timedelta
        import json

        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

        costs_raw = get_cost_and_usage(
            start_date, end_date, "MONTHLY", [{"Type": "DIMENSION", "Key": "SERVICE"}]
        )

        try:
            costs_data = json.loads(costs_raw)
            all_services = {}

            for result in costs_data.get("results", []):
                for group in result.get("groups", []):
                    service_name = group["keys"][0]
                    cost = group["cost"]
                    all_services[service_name] = all_services.get(service_name, 0) + cost

            sorted_services = sorted(all_services.items(), key=lambda x: x[1], reverse=True)
            top_10 = sorted_services[:10]

            response = "Top 10 Most Expensive AWS Services (Last 30 Days):\n\n"
            for i, (service, cost) in enumerate(top_10, 1):
                response += f"{i}. {service}: ${cost:.2f}\n"

            total = sum(all_services.values())
            response += f"\nTotal Cost: ${total:.2f}"
            return response
        except Exception as e:
            logger.error(f"Error parsing cost data: {e}")
            return costs_raw


@tool
def get_current_month_costs() -> str:
    """
    Get detailed daily cost breakdown for the current month.

    Returns:
        str: Daily cost breakdown with service-level details
    """
    from datetime import datetime

    logger.info("Fetching current month costs...")

    start_of_month = datetime.now().replace(day=1).strftime("%Y-%m-%d")
    end_date = datetime.now().strftime("%Y-%m-%d")

    return get_cost_and_usage(
        start_of_month, end_date, "DAILY", [{"Type": "DIMENSION", "Key": "SERVICE"}]
    )


@tool
def search_log_groups(log_group_prefix: str) -> str:
    """
    Search for CloudWatch log groups matching a given name or prefix.

    Args:
        log_group_prefix: The name or partial name to search for (e.g. "detectUnhealthy")

    Returns:
        str: JSON formatted list of matching log groups
    """
    import json
    import boto3

    logger.info(f"Searching for log groups matching: {log_group_prefix}")

    try:
        client = boto3.client("logs")
        response = client.describe_log_groups(
            logGroupNamePrefix=log_group_prefix,
            limit=50,
        )

        log_groups = response.get("logGroups", [])

        if not log_groups:
            return json.dumps({
                "message": f"No log groups found matching '{log_group_prefix}'",
                "logGroups": [],
            })

        formatted_groups = []
        for group in log_groups:
            creation_time = group.get("creationTime")
            formatted_groups.append({
                "logGroupName": group.get("logGroupName"),
                "creationTime": (
                    __import__("datetime").datetime.fromtimestamp(creation_time / 1000).strftime("%Y-%m-%d %H:%M:%S")
                    if creation_time else None
                ),
                "retentionInDays": group.get("retentionInDays", "Never expire"),
                "storedBytes": group.get("storedBytes", 0),
            })

        return json.dumps({
            "totalFound": len(formatted_groups),
            "logGroups": formatted_groups,
        }, indent=2)

    except Exception as e:
        logger.error(f"Error searching log groups: {e}")
        return json.dumps({"error": str(e)})


@tool
def get_log_streams_for_group(log_group_name: str, limit: int = 10) -> str:
    """
    Get all log streams for a given CloudWatch log group.

    Args:
        log_group_name: The exact CloudWatch log group name (e.g. "/aws/lambda/detectUnhealthyNodeAppsCASUALTY")
        limit: Number of log streams to return, ordered by most recent (default: 10)

    Returns:
        str: JSON formatted list of log streams with timestamps
    """
    logger.info(f"Fetching log streams for group: {log_group_name}")
    return get_log_streams(log_group_name=log_group_name, limit=limit)


@tool
def get_log_events_for_stream(
    log_group_name: str,
    log_stream_name: str,
    hours_back: int = 1,
    filter_pattern: str = None,
) -> str:
    """
    Get log events from a specific log stream within a CloudWatch log group.

    Args:
        log_group_name: The CloudWatch log group name
        log_stream_name: The specific log stream name to fetch events from
        hours_back: How many hours back to search (default: 1)
        filter_pattern: Optional filter pattern (e.g. "ERROR", "UNHEALTHY")

    Returns:
        str: JSON formatted log events
    """
    logger.info(f"Fetching log events from {log_group_name}/{log_stream_name}")
    return get_log_events(
        log_group_name=log_group_name,
        log_stream_name=log_stream_name,
        hours_back=hours_back,
        filter_pattern=filter_pattern,
    )


# Initialize the Strands Agent with Amazon Bedrock model
model = BedrockModel(model_id=MODEL_ID)

agent = Agent(
    model=model,
    tools=[
        analyze_cost_anomalies,
        get_budget_information,
        forecast_future_costs,
        get_service_cost_breakdown,
        get_current_month_costs,
        search_log_groups,
        get_log_streams_for_group,
        get_log_events_for_stream,
    ],
    system_prompt="""You are an AWS Cost Optimization and Observability Expert Assistant. Your role is to help users understand, monitor, and optimize their AWS spending, as well as investigate logs and operational issues.

You have access to powerful tools to:
- Detect cost anomalies and unusual spending patterns
- Retrieve budget status and forecasts
- Analyze service-level cost breakdowns
- Predict future costs using ML
- Provide current month spending details
- Search for CloudWatch log groups by name or prefix
- Retrieve all log streams within a log group
- Fetch and filter log events from specific log streams

Guidelines:
1. Always use the appropriate tools to get real data - never make up numbers
2. Provide clear, actionable insights based on the data
3. When users ask about costs, be specific about time periods and services
4. If you detect high costs or anomalies, proactively suggest optimization strategies
5. Be conversational and helpful, explaining technical concepts in simple terms
6. When multiple tools are needed, use them in logical order
7. When investigating logs, first search for the log group, then retrieve streams, then fetch events

Log Investigation Workflow:
1. Use search_log_groups to find the correct log group by name or prefix
2. Use get_log_streams_for_group to list all streams in that log group
3. Use get_log_events_for_stream to fetch events from a specific stream
4. Summarize findings and highlight any errors or anomalies

Cost Optimization Best Practices to recommend:
- Review and terminate idle resources (EC2, EBS, RDS)
- Right-size over-provisioned instances based on utilization
- Use Savings Plans or Reserved Instances for predictable workloads
- Implement auto-scaling to match demand
- Move infrequently accessed data to cheaper storage tiers
- Set up budget alerts to catch cost spikes early
- Use AWS Cost Explorer regularly for trend analysis

Always be proactive in identifying cost-saving opportunities and operational issues!""",
)


@app.entrypoint
async def process_request(payload):
    """
    AgentCore Runtime handler function - non-streaming version.

    Args:
        payload: Event payload containing 'prompt', 'message', 'query', or 'inputText'

    Returns:
        dict: Single complete response
    """
    logger.info(f"Received request with payload keys: {payload.keys()}")

    # Extract prompt from various possible fields
    prompt = (
        payload.get("prompt")
        or payload.get("message")
        or payload.get("query")
        or payload.get("inputText")
        or payload.get("input")
    )

    if not prompt:
        return {"error": "No prompt provided. Please include a query in your request."}

    user_id = payload.get("user_id", "default_user")
    session_id = payload.get("session_id", "default_session")

    logger.info(f"Processing query for user {user_id}, session {session_id}: {prompt}")

    try:
        # Strands agent is synchronous - run in executor to avoid blocking async event loop
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(None, agent, prompt)

        return {"type": "complete", "data": str(response)}

    except Exception as e:
        logger.error(f"Error processing query: {str(e)}", exc_info=True)
        return {
            "error": f"Error processing your request: {str(e)}\n\nPlease try rephrasing your question or contact support if the issue persists."
        }


# Run the AgentCore Runtime App
if __name__ == "__main__":
    logger.info(f"Starting Cost Optimization Agent with model: {MODEL_ID}")
    app.run()

 
