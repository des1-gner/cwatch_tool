import json
import logging
import boto3
from datetime import datetime, timedelta
from typing import Optional

logger = logging.getLogger(__name__)


def get_log_streams(
    log_group_name: str,
    limit: int = 10,
    order_by: str = "LastEventTime",
) -> str:
    try:
        client = boto3.client("logs")
        response = client.describe_log_streams(
            logGroupName=log_group_name,
            orderBy=order_by,
            descending=True,
            limit=limit,
        )
        streams = response.get("logStreams", [])
        if not streams:
            return json.dumps({"message": f"No log streams found in {log_group_name}", "streams": []})
        formatted_streams = []
        for stream in streams:
            first_event = stream.get("firstEventTimestamp")
            last_event = stream.get("lastEventTimestamp")
            creation_time = stream.get("creationTime")
            formatted_streams.append({
                "logStreamName": stream.get("logStreamName"),
                "creationTime": datetime.fromtimestamp(creation_time / 1000).strftime("%Y-%m-%d %H:%M:%S") if creation_time else None,
                "firstEventTime": datetime.fromtimestamp(first_event / 1000).strftime("%Y-%m-%d %H:%M:%S") if first_event else None,
                "lastEventTime": datetime.fromtimestamp(last_event / 1000).strftime("%Y-%m-%d %H:%M:%S") if last_event else None,
                "storedBytes": stream.get("storedBytes", 0),
            })
        return json.dumps({"logGroupName": log_group_name, "totalStreams": len(formatted_streams), "streams": formatted_streams}, indent=2)
    except Exception as e:
        logger.error(f"Error fetching log streams: {e}")
        return json.dumps({"error": str(e)})


def get_log_events(
    log_group_name: str,
    log_stream_name: Optional[str] = None,
    hours_back: int = 1,
    limit: int = 100,
    filter_pattern: Optional[str] = None,
) -> str:
    try:
        client = boto3.client("logs")
        start_time = int((datetime.now() - timedelta(hours=hours_back)).timestamp() * 1000)
        end_time = int(datetime.now().timestamp() * 1000)
        kwargs = {
            "logGroupName": log_group_name,
            "startTime": start_time,
            "endTime": end_time,
            "limit": limit,
        }
        if log_stream_name:
            kwargs["logStreamNames"] = [log_stream_name]
        if filter_pattern:
            kwargs["filterPattern"] = filter_pattern
        response = client.filter_log_events(**kwargs)
        events = response.get("events", [])
        if not events:
            return json.dumps({"message": "No log events found", "logGroupName": log_group_name, "events": []})
        formatted_events = []
        for event in events:
            timestamp = event.get("timestamp")
            formatted_events.append({
                "timestamp": datetime.fromtimestamp(timestamp / 1000).strftime("%Y-%m-%d %H:%M:%S") if timestamp else None,
                "logStreamName": event.get("logStreamName"),
                "message": event.get("message", "").strip(),
            })
        return json.dumps({"logGroupName": log_group_name, "totalEvents": len(formatted_events), "events": formatted_events}, indent=2)
    except Exception as e:
        logger.error(f"Error fetching log events: {e}")
        return json.dumps({"error": str(e)})
