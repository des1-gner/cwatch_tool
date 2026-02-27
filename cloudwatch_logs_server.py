"""
CloudWatch Logs Server for SRE Agent
Replaces synthetic log data with real CloudWatch Logs from SageMaker Training Jobs

Configuration:
- LOG_GROUP_NAME: /aws/sagemaker/TrainingJobs
- AWS_REGION: us-east-1

Required IAM Permissions:
- logs:DescribeLogGroups
- logs:DescribeLogStreams
- logs:FilterLogEvents
- logs:StartQuery
- logs:GetQueryResults

Usage:
    python cloudwatch_logs_server.py --host localhost --port 8012
    
    # With custom log group
    python cloudwatch_logs_server.py --host localhost --port 8012 \
        --log-group /aws/lambda/my-function --region us-west-2
"""
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Any
from collections import Counter

import boto3
from botocore.exceptions import ClientError
from fastapi import (
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
)
from fastapi.responses import JSONResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)

app = FastAPI(title="CloudWatch Logs API", version="1.0.0")

# CloudWatch configuration
LOG_GROUP_NAME = "/aws/bedrock-agentcore/runtimes/dasdasda-yLje5g754L-DEFAULT"
AWS_REGION = "us-east-1"

# Initialize CloudWatch Logs client
try:
    cloudwatch_logs = boto3.client('logs', region_name=AWS_REGION)
    logging.info(f"Initialized CloudWatch Logs client for region {AWS_REGION}")
except Exception as e:
    logging.error(f"Failed to initialize CloudWatch Logs client: {e}")
    raise RuntimeError(f"Cannot initialize CloudWatch client: {e}") from e

# Simple API key validation
EXPECTED_API_KEY = None

def _validate_api_key(x_api_key: str = Header(None, alias="X-API-Key")):
    """Validate API key from header (disabled for local testing)"""
    # Skip validation if EXPECTED_API_KEY is None
    if EXPECTED_API_KEY is None:
        return None
    if not x_api_key or x_api_key != EXPECTED_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key


def _parse_time_window(time_window: str) -> tuple:
    """Convert time window string to start and end timestamps in seconds"""
    end_time = datetime.now(timezone.utc)
    
    time_map = {
        "1h": timedelta(hours=1),
        "6h": timedelta(hours=6),
        "24h": timedelta(days=1),
        "7d": timedelta(days=7),
    }
    
    delta = time_map.get(time_window, timedelta(days=1))
    start_time = end_time - delta
    
    # CloudWatch uses seconds, not milliseconds
    return int(start_time.timestamp()), int(end_time.timestamp())


def _query_cloudwatch_logs(
    query_string: str,
    start_time: int,
    end_time: int,
    limit: int = 100
) -> List[Dict[str, Any]]:
    """Execute CloudWatch Insights query and return results"""
    try:
        logging.info(f"Starting CloudWatch query: {query_string[:100]}...")
        
        # Start the query
        response = cloudwatch_logs.start_query(
            logGroupName=LOG_GROUP_NAME,
            startTime=start_time,
            endTime=end_time,
            queryString=query_string,
            limit=limit
        )
        
        query_id = response['queryId']
        logging.info(f"Query started with ID: {query_id}")
        
        # Poll for query completion
        max_attempts = 30
        for attempt in range(max_attempts):
            import time
            time.sleep(0.5)
            
            result = cloudwatch_logs.get_query_results(queryId=query_id)
            status = result['status']
            
            logging.info(f"Query status (attempt {attempt+1}): {status}")
            
            if status == 'Complete':
                results = result.get('results', [])
                logging.info(f"Query completed with {len(results)} results")
                return results
            elif status == 'Failed':
                logging.error(f"Query failed: {result}")
                return []
        
        logging.warning(f"Query timed out after {max_attempts} attempts")
        return []
        
    except ClientError as e:
        logging.error(f"CloudWatch query error: {e}")
        raise HTTPException(status_code=500, detail=f"CloudWatch query failed: {str(e)}")


def _format_log_entry(result_fields: List[Dict[str, str]]) -> Dict[str, Any]:
    """Convert CloudWatch Insights result fields to log entry format"""
    log_entry = {}
    for field in result_fields:
        field_name = field.get('field', '')
        field_value = field.get('value', '')
        
        if field_name == '@timestamp':
            log_entry['timestamp'] = field_value
        elif field_name == '@message':
            log_entry['message'] = field_value
        elif field_name == '@logStream':
            log_entry['service'] = field_value.split('/')[-1]  # Extract job name
        else:
            log_entry[field_name] = field_value
    
    # Infer log level from message content
    message = log_entry.get('message', '').upper()
    if 'ERROR' in message or 'EXCEPTION' in message or 'FAILED' in message:
        log_entry['level'] = 'ERROR'
    elif 'WARN' in message or 'WARNING' in message:
        log_entry['level'] = 'WARN'
    elif 'DEBUG' in message:
        log_entry['level'] = 'DEBUG'
    else:
        log_entry['level'] = 'INFO'
    
    return log_entry


@app.get("/logs/search")
async def search_logs(
    pattern: str = Query(..., description="Search pattern or keyword"),
    start_time: Optional[str] = Query(None, description="Start time for log search (ISO format)"),
    end_time: Optional[str] = Query(None, description="End time for log search (ISO format)"),
    log_level: Optional[str] = Query(
        None, enum=["ERROR", "WARN", "INFO", "DEBUG"], description="Filter by log level"
    ),
    api_key: str = Depends(_validate_api_key),
):
    """Search CloudWatch logs by pattern/timeframe"""
    try:
        # Parse time range
        if start_time and end_time:
            start_ts = int(datetime.fromisoformat(start_time.replace('Z', '+00:00')).timestamp())
            end_ts = int(datetime.fromisoformat(end_time.replace('Z', '+00:00')).timestamp())
        else:
            start_ts, end_ts = _parse_time_window("24h")
        
        # Build CloudWatch Insights query
        query = f"""
        fields @timestamp, @message, @logStream
        | filter @message like /{pattern}/
        | sort @timestamp desc
        | limit 100
        """
        
        # Execute query
        results = _query_cloudwatch_logs(query, start_ts, end_ts)
        
        # Format results
        logs = [_format_log_entry(result) for result in results]
        
        # Filter by log level if specified
        if log_level:
            logs = [log for log in logs if log.get('level') == log_level]
        
        return {"logs": logs}
        
    except Exception as e:
        logging.error(f"Error searching logs: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/logs/errors")
async def get_error_logs(
    since: Optional[str] = Query(None, description="Get errors since this timestamp"),
    service: Optional[str] = Query(None, description="Filter by service name (training job)"),
    api_key: str = Depends(_validate_api_key),
):
    """Retrieve error-specific entries from CloudWatch"""
    try:
        # Parse time range - look back 7 days to ensure we catch recent logs
        if since:
            start_ts = int(datetime.fromisoformat(since.replace('Z', '+00:00')).timestamp() * 1000)
            end_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
        else:
            # Look back 7 days in milliseconds
            end_time = datetime.now(timezone.utc)
            start_time = end_time - timedelta(days=7)
            start_ts = int(start_time.timestamp() * 1000)
            end_ts = int(end_time.timestamp() * 1000)
        
        logging.info(f"Querying error logs from {start_ts} to {end_ts} (milliseconds)")
        
        # Use filterLogEvents instead of Insights for more reliable results
        response = cloudwatch_logs.filter_log_events(
            logGroupName=LOG_GROUP_NAME,
            startTime=start_ts,
            endTime=end_ts,
            filterPattern='?ERROR ?Error ?error ?Exception ?exception ?Failed ?failed',
            limit=100
        )
        
        errors = []
        for event in response.get('events', []):
            errors.append({
                'timestamp': datetime.fromtimestamp(event['timestamp'] / 1000, tz=timezone.utc).isoformat(),
                'message': event['message'],
                'service': event.get('logStreamName', '').split('/')[-1],
                'level': 'ERROR'
            })
        
        logging.info(f"Found {len(errors)} error log entries")
        return {"errors": errors}
        
    except Exception as e:
        logging.error(f"Error retrieving error logs: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/logs/patterns")
async def analyze_log_patterns(
    time_window: Optional[str] = Query(
        "24h",
        enum=["1h", "6h", "24h", "7d"],
        description="Time window for pattern analysis",
    ),
    min_occurrences: int = Query(
        5, ge=1, description="Minimum occurrences to be considered a pattern"
    ),
    api_key: str = Depends(_validate_api_key),
):
    """Identify recurring issues in CloudWatch logs"""
    try:
        start_ts, end_ts = _parse_time_window(time_window)
        
        # Query for error patterns
        query = """
        fields @timestamp, @message
        | filter @message like /ERROR/ or @message like /Exception/ or @message like /Failed/
        | limit 1000
        """
        
        results = _query_cloudwatch_logs(query, start_ts, end_ts, limit=1000)
        
        # Extract and count error patterns
        error_messages = []
        for result in results:
            for field in result:
                if field.get('field') == '@message':
                    msg = field.get('value', '')
                    # Extract first 100 chars as pattern
                    pattern = msg[:100] if len(msg) > 100 else msg
                    error_messages.append(pattern)
        
        # Count patterns
        pattern_counts = Counter(error_messages)
        
        # Format patterns
        patterns = []
        for pattern, count in pattern_counts.most_common():
            if count >= min_occurrences:
                patterns.append({
                    "pattern": pattern,
                    "count": count,
                    "severity": "HIGH" if count > 50 else "MEDIUM" if count > 10 else "LOW"
                })
        
        return {"patterns": patterns}
        
    except Exception as e:
        logging.error(f"Error analyzing log patterns: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/logs/recent")
async def get_recent_logs(
    limit: int = Query(
        100, ge=1, le=1000, description="Number of recent logs to return"
    ),
    service: Optional[str] = Query(None, description="Filter by service name (training job)"),
    api_key: str = Depends(_validate_api_key),
):
    """Fetch latest log entries from CloudWatch"""
    try:
        # Use 7 days for recent logs to ensure we get data
        # Note: Current date is Feb 25, 2026, logs from Feb 24 should be within range
        start_ts, end_ts = _parse_time_window("7d")
        logging.info(f"Querying logs from {start_ts} to {end_ts} (timestamps in seconds)")
        logging.info(f"Date range: {datetime.fromtimestamp(start_ts, tz=timezone.utc)} to {datetime.fromtimestamp(end_ts, tz=timezone.utc)}")
        
        # Build query
        query = f"""
        fields @timestamp, @message, @logStream
        | sort @timestamp desc
        | limit {limit}
        """
        
        # Execute query
        results = _query_cloudwatch_logs(query, start_ts, end_ts, limit=limit)
        
        # Format results
        logs = [_format_log_entry(result) for result in results]
        
        # Filter by service if specified
        if service:
            logs = [log for log in logs if service in log.get('service', '')]
        
        return {"logs": logs}
        
    except Exception as e:
        logging.error(f"Error retrieving recent logs: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/logs/count")
async def count_log_events(
    event_type: str = Query(..., description="Type of event to count (e.g., 'error', 'warning')"),
    time_window: Optional[str] = Query(
        "24h", enum=["1h", "6h", "24h", "7d"], description="Time window for counting"
    ),
    group_by: Optional[str] = Query(
        None,
        enum=["service", "level", "hour"],
        description="Group results by this field",
    ),
    api_key: str = Depends(_validate_api_key),
):
    """Count occurrences of specific events in CloudWatch logs"""
    try:
        start_ts, end_ts = _parse_time_window(time_window)
        
        # Build query based on event type
        if event_type.lower() == "error":
            filter_clause = "filter @message like /ERROR/ or @message like /Exception/"
        elif event_type.lower() == "warning":
            filter_clause = "filter @message like /WARN/ or @message like /Warning/"
        else:
            filter_clause = f"filter @message like /{event_type}/"
        
        query = f"""
        fields @timestamp, @message, @logStream
        | {filter_clause}
        | limit 1000
        """
        
        results = _query_cloudwatch_logs(query, start_ts, end_ts, limit=1000)
        total_count = len(results)
        
        # Group results if requested
        counts = []
        if group_by == "service":
            services = Counter()
            for result in results:
                for field in result:
                    if field.get('field') == '@logStream':
                        service = field.get('value', '').split('/')[-1]
                        services[service] += 1
            
            counts = [
                {"group": service, "count": count, "percentage": (count / total_count * 100) if total_count > 0 else 0}
                for service, count in services.most_common()
            ]
        
        return {"total_count": total_count, "counts": counts}
        
    except Exception as e:
        logging.error(f"Error counting log events: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/")
async def health_check():
    """Health check endpoint - no auth required"""
    return {"status": "healthy", "service": "cloudwatch-logs-api", "log_group": LOG_GROUP_NAME}


@app.get("/logs/test")
async def test_logs(api_key: str = Depends(_validate_api_key)):
    """Test endpoint to fetch logs from last 6 months"""
    try:
        # Query last 6 months
        end_time = datetime.now(timezone.utc)
        start_time = end_time - timedelta(days=180)
        start_ts = int(start_time.timestamp())
        end_ts = int(end_time.timestamp())
        
        logging.info(f"Test query from {start_time} to {end_time}")
        
        query = """
        fields @timestamp, @message, @logStream
        | sort @timestamp desc
        | limit 10
        """
        
        results = _query_cloudwatch_logs(query, start_ts, end_ts, limit=10)
        logs = [_format_log_entry(result) for result in results]
        
        return {
            "logs": logs,
            "count": len(logs),
            "time_range": {
                "start": start_time.isoformat(),
                "end": end_time.isoformat()
            }
        }
    except Exception as e:
        logging.error(f"Error in test endpoint: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/logs/debug")
async def debug_logs(api_key: str = Depends(_validate_api_key)):
    """Debug endpoint to check log group and streams"""
    try:
        results = {}
        
        # 1. Check log group exists
        try:
            response = cloudwatch_logs.describe_log_groups(
                logGroupNamePrefix=LOG_GROUP_NAME
            )
            log_groups = response.get('logGroups', [])
            results['log_group'] = {
                'exists': len(log_groups) > 0,
                'name': log_groups[0]['logGroupName'] if log_groups else None,
                'stored_bytes': log_groups[0].get('storedBytes', 0) if log_groups else 0
            }
        except Exception as e:
            results['log_group'] = {'error': str(e)}
        
        # 2. List recent log streams
        try:
            response = cloudwatch_logs.describe_log_streams(
                logGroupName=LOG_GROUP_NAME,
                orderBy='LastEventTime',
                descending=True,
                limit=5
            )
            streams = response.get('logStreams', [])
            results['log_streams'] = []
            for stream in streams:
                last_event = stream.get('lastEventTimestamp', 0)
                results['log_streams'].append({
                    'name': stream['logStreamName'],
                    'last_event_time': datetime.fromtimestamp(last_event / 1000, tz=timezone.utc).isoformat() if last_event else None,
                    'last_ingestion_time': datetime.fromtimestamp(stream.get('lastIngestionTime', 0) / 1000, tz=timezone.utc).isoformat() if stream.get('lastIngestionTime') else None
                })
        except Exception as e:
            results['log_streams'] = {'error': str(e)}
        
        # 3. Try to get events from specific stream (Feb 24 logs)
        try:
            target_stream = "2026/02/24/[runtime-logs-8610ab2d-bed7-41ee-b125-46a23af924e5]f4368d65-62f8-4f60-88a7-bcbfa826e46d"
            response = cloudwatch_logs.get_log_events(
                logGroupName=LOG_GROUP_NAME,
                logStreamName=target_stream,
                limit=10,
                startFromHead=False  # Get most recent
            )
            events = response.get('events', [])
            results['feb24_stream'] = {
                'stream_name': target_stream,
                'event_count': len(events),
                'events': [
                    {
                        'timestamp': datetime.fromtimestamp(e['timestamp'] / 1000, tz=timezone.utc).isoformat(),
                        'message': e['message'][:200]  # First 200 chars
                    }
                    for e in events[:5]
                ]
            }
        except Exception as e:
            results['feb24_stream'] = {'error': str(e)}
        
        # 4. Try filter_log_events with different time ranges
        try:
            # Feb 24, 2026 00:00:00 to Feb 25, 2026 23:59:59
            feb24_start = datetime(2026, 2, 24, 0, 0, 0, tzinfo=timezone.utc)
            feb25_end = datetime(2026, 2, 25, 23, 59, 59, tzinfo=timezone.utc)
            
            response = cloudwatch_logs.filter_log_events(
                logGroupName=LOG_GROUP_NAME,
                startTime=int(feb24_start.timestamp() * 1000),
                endTime=int(feb25_end.timestamp() * 1000),
                limit=10
            )
            events = response.get('events', [])
            results['filter_feb24'] = {
                'time_range': f"{feb24_start.isoformat()} to {feb25_end.isoformat()}",
                'event_count': len(events),
                'events': [
                    {
                        'timestamp': datetime.fromtimestamp(e['timestamp'] / 1000, tz=timezone.utc).isoformat(),
                        'stream': e.get('logStreamName', 'N/A'),
                        'message': e['message'][:200]
                    }
                    for e in events[:5]
                ]
            }
        except Exception as e:
            results['filter_feb24'] = {'error': str(e)}
        
        return results
        
    except Exception as e:
        logging.error(f"Error in debug endpoint: {str(e)}")
        return JSONResponse(status_code=500, content={"error": str(e)})


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="CloudWatch Logs API Server")
    parser.add_argument(
        "--host",
        type=str,
        required=True,
        help="Host to bind to (REQUIRED - must match SSL certificate hostname if using SSL)",
    )
    parser.add_argument("--ssl-keyfile", type=str, help="Path to SSL private key file")
    parser.add_argument("--ssl-certfile", type=str, help="Path to SSL certificate file")
    parser.add_argument("--port", type=int, default=8012, help="Port to bind to")
    parser.add_argument("--log-group", type=str, help="CloudWatch Log Group name")
    parser.add_argument("--region", type=str, help="AWS region")

    args = parser.parse_args()

    # Override defaults if provided
    if args.log_group:
        LOG_GROUP_NAME = args.log_group
    if args.region:
        AWS_REGION = args.region
        cloudwatch_logs = boto3.client('logs', region_name=AWS_REGION)

    port = args.port

    # Configure SSL if both cert files are provided
    ssl_config = {}
    if args.ssl_keyfile and args.ssl_certfile:
        ssl_config = {
            "ssl_keyfile": args.ssl_keyfile,
            "ssl_certfile": args.ssl_certfile,
        }
        protocol = "HTTPS"
    else:
        protocol = "HTTP"

    logging.info(f"Starting CloudWatch Logs server on {protocol}://{args.host}:{port}")
    logging.info(f"Monitoring log group: {LOG_GROUP_NAME} in region {AWS_REGION}")
    uvicorn.run(app, host=args.host, port=port, **ssl_config)
