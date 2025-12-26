"""
Pipeline Monitoring and Alerting System
Monitors data pipeline health, latency, and data quality metrics

Features:
- Real-time pipeline health monitoring
- Latency tracking and SLA management
- Data quality metric dashboards
- Alert routing and escalation
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from enum import Enum
import json

from google.cloud import monitoring_v3
from google.cloud import bigquery
from google.cloud import pubsub_v1
from google.cloud.monitoring_v3 import AlertPolicy, NotificationChannel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class MetricType(Enum):
    """Types of pipeline metrics."""
    LATENCY = "latency"
    THROUGHPUT = "throughput"
    ERROR_RATE = "error_rate"
    DATA_QUALITY = "data_quality"
    FRESHNESS = "freshness"


@dataclass
class PipelineMetric:
    """Pipeline metric data point."""
    metric_name: str
    metric_type: MetricType
    value: float
    unit: str
    pipeline_name: str
    timestamp: str
    labels: Dict[str, str]


@dataclass
class PipelineAlert:
    """Pipeline alert."""
    alert_id: str
    severity: AlertSeverity
    title: str
    message: str
    pipeline_name: str
    metric_name: str
    current_value: float
    threshold_value: float
    timestamp: str
    acknowledged: bool = False


class CloudMonitoringClient:
    """
    Client for Google Cloud Monitoring.
    Creates and manages custom metrics and alerts.
    """

    CUSTOM_METRIC_PREFIX = "custom.googleapis.com/clinical_pipeline"

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.project_name = f"projects/{project_id}"
        self.client = monitoring_v3.MetricServiceClient()
        self.alert_client = monitoring_v3.AlertPolicyServiceClient()

    def create_metric_descriptor(
        self,
        metric_name: str,
        description: str,
        metric_type: str = "GAUGE",
        value_type: str = "DOUBLE",
        unit: str = "1",
        labels: Optional[List[Dict[str, str]]] = None
    ):
        """
        Create a custom metric descriptor.

        Args:
            metric_name: Name of the metric
            description: Metric description
            metric_type: GAUGE, CUMULATIVE, or DELTA
            value_type: DOUBLE, INT64, etc.
            unit: Unit of measurement
            labels: Optional label descriptors
        """
        descriptor = monitoring_v3.MetricDescriptor()
        descriptor.type = f"{self.CUSTOM_METRIC_PREFIX}/{metric_name}"
        descriptor.metric_kind = getattr(
            monitoring_v3.MetricDescriptor.MetricKind,
            metric_type
        )
        descriptor.value_type = getattr(
            monitoring_v3.MetricDescriptor.ValueType,
            value_type
        )
        descriptor.unit = unit
        descriptor.description = description
        descriptor.display_name = metric_name.replace("_", " ").title()

        if labels:
            for label in labels:
                label_descriptor = monitoring_v3.LabelDescriptor()
                label_descriptor.key = label["key"]
                label_descriptor.value_type = monitoring_v3.LabelDescriptor.ValueType.STRING
                label_descriptor.description = label.get("description", "")
                descriptor.labels.append(label_descriptor)

        try:
            self.client.create_metric_descriptor(
                name=self.project_name,
                metric_descriptor=descriptor
            )
            logger.info(f"Created metric descriptor: {metric_name}")
        except Exception as e:
            logger.warning(f"Metric descriptor may already exist: {e}")

    def write_metric(self, metric: PipelineMetric):
        """
        Write a metric data point to Cloud Monitoring.

        Args:
            metric: PipelineMetric to write
        """
        series = monitoring_v3.TimeSeries()
        series.metric.type = f"{self.CUSTOM_METRIC_PREFIX}/{metric.metric_name}"

        # Add labels
        for key, value in metric.labels.items():
            series.metric.labels[key] = value

        series.resource.type = "global"
        series.resource.labels["project_id"] = self.project_id

        # Create data point
        now = datetime.utcnow()
        seconds = int(now.timestamp())
        nanos = int((now.timestamp() - seconds) * 10**9)

        interval = monitoring_v3.TimeInterval()
        interval.end_time.seconds = seconds
        interval.end_time.nanos = nanos

        point = monitoring_v3.Point()
        point.interval = interval
        point.value.double_value = metric.value

        series.points.append(point)

        try:
            self.client.create_time_series(
                name=self.project_name,
                time_series=[series]
            )
        except Exception as e:
            logger.error(f"Failed to write metric: {e}")

    def create_alert_policy(
        self,
        policy_name: str,
        display_name: str,
        metric_filter: str,
        threshold: float,
        comparison: str = "COMPARISON_GT",
        duration_seconds: int = 300,
        notification_channels: Optional[List[str]] = None
    ):
        """
        Create an alerting policy.

        Args:
            policy_name: Unique policy name
            display_name: Human-readable name
            metric_filter: Monitoring filter expression
            threshold: Alert threshold value
            comparison: Comparison operator
            duration_seconds: Duration before triggering
            notification_channels: List of notification channel IDs
        """
        condition = monitoring_v3.AlertPolicy.Condition()
        condition.display_name = f"{display_name} Condition"
        condition.condition_threshold.filter = metric_filter
        condition.condition_threshold.comparison = getattr(
            monitoring_v3.ComparisonType,
            comparison
        )
        condition.condition_threshold.threshold_value = threshold
        condition.condition_threshold.duration.seconds = duration_seconds
        condition.condition_threshold.aggregations.append(
            monitoring_v3.Aggregation(
                alignment_period={"seconds": 60},
                per_series_aligner=monitoring_v3.Aggregation.Aligner.ALIGN_MEAN
            )
        )

        policy = monitoring_v3.AlertPolicy()
        policy.display_name = display_name
        policy.conditions.append(condition)
        policy.combiner = monitoring_v3.AlertPolicy.ConditionCombinerType.OR

        if notification_channels:
            policy.notification_channels.extend(notification_channels)

        try:
            created_policy = self.alert_client.create_alert_policy(
                name=self.project_name,
                alert_policy=policy
            )
            logger.info(f"Created alert policy: {created_policy.name}")
            return created_policy
        except Exception as e:
            logger.error(f"Failed to create alert policy: {e}")
            return None


class PipelineHealthMonitor:
    """
    Monitors pipeline health and generates metrics.
    """

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.bq_client = bigquery.Client(project=project_id)
        self.monitoring_client = CloudMonitoringClient(project_id)
        self._setup_metric_descriptors()

    def _setup_metric_descriptors(self):
        """Create custom metric descriptors."""
        metrics = [
            {
                "name": "ingestion_latency_seconds",
                "description": "Time from event creation to ingestion",
                "unit": "s",
                "labels": [
                    {"key": "pipeline", "description": "Pipeline name"},
                    {"key": "data_type", "description": "Type of data"}
                ]
            },
            {
                "name": "records_processed",
                "description": "Number of records processed",
                "unit": "1",
                "metric_type": "CUMULATIVE",
                "labels": [
                    {"key": "pipeline", "description": "Pipeline name"},
                    {"key": "status", "description": "Processing status"}
                ]
            },
            {
                "name": "data_quality_score",
                "description": "Data quality validation score",
                "unit": "%",
                "labels": [
                    {"key": "table", "description": "Table name"},
                    {"key": "suite", "description": "Expectation suite"}
                ]
            },
            {
                "name": "feature_freshness_minutes",
                "description": "Minutes since last feature update",
                "unit": "min",
                "labels": [
                    {"key": "feature_table", "description": "Feature table name"}
                ]
            },
            {
                "name": "model_prediction_latency_ms",
                "description": "Model prediction latency",
                "unit": "ms",
                "labels": [
                    {"key": "model", "description": "Model name"},
                    {"key": "endpoint", "description": "Endpoint name"}
                ]
            },
            {
                "name": "alert_count",
                "description": "Number of clinical alerts generated",
                "unit": "1",
                "metric_type": "CUMULATIVE",
                "labels": [
                    {"key": "severity", "description": "Alert severity"},
                    {"key": "model", "description": "Risk model"}
                ]
            }
        ]

        for metric in metrics:
            self.monitoring_client.create_metric_descriptor(**metric)

    def check_streaming_latency(self) -> Dict[str, float]:
        """
        Check latency of streaming pipelines.

        Returns:
            Dictionary of latency values by data type
        """
        query = f"""
        SELECT
            'vitals' AS data_type,
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(_ingestion_timestamp), SECOND) AS latency_seconds,
            COUNT(*) AS record_count
        FROM `{self.project_id}.clinical_raw.raw_vitals`
        WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)

        UNION ALL

        SELECT
            'labs' AS data_type,
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(_ingestion_timestamp), SECOND) AS latency_seconds,
            COUNT(*) AS record_count
        FROM `{self.project_id}.clinical_raw.raw_labs`
        WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)

        UNION ALL

        SELECT
            'admissions' AS data_type,
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(_ingestion_timestamp), SECOND) AS latency_seconds,
            COUNT(*) AS record_count
        FROM `{self.project_id}.clinical_raw.raw_admissions`
        WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
        """

        results = {}
        for row in self.bq_client.query(query).result():
            results[row.data_type] = {
                "latency_seconds": row.latency_seconds,
                "record_count": row.record_count
            }

            # Write metric
            metric = PipelineMetric(
                metric_name="ingestion_latency_seconds",
                metric_type=MetricType.LATENCY,
                value=float(row.latency_seconds) if row.latency_seconds else 0,
                unit="s",
                pipeline_name="streaming_ingestion",
                timestamp=datetime.utcnow().isoformat(),
                labels={
                    "pipeline": "streaming_ingestion",
                    "data_type": row.data_type
                }
            )
            self.monitoring_client.write_metric(metric)

        return results

    def check_feature_freshness(self) -> Dict[str, float]:
        """
        Check freshness of feature tables.

        Returns:
            Dictionary of freshness values by table
        """
        query = f"""
        SELECT
            'ml_features' AS table_name,
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(feature_timestamp), MINUTE) AS freshness_minutes
        FROM `{self.project_id}.feature_store.ml_features`
        """

        results = {}
        for row in self.bq_client.query(query).result():
            results[row.table_name] = row.freshness_minutes

            metric = PipelineMetric(
                metric_name="feature_freshness_minutes",
                metric_type=MetricType.FRESHNESS,
                value=float(row.freshness_minutes) if row.freshness_minutes else 0,
                unit="min",
                pipeline_name="feature_pipeline",
                timestamp=datetime.utcnow().isoformat(),
                labels={"feature_table": row.table_name}
            )
            self.monitoring_client.write_metric(metric)

        return results

    def check_data_quality(self) -> Dict[str, float]:
        """
        Check latest data quality scores.

        Returns:
            Dictionary of quality scores by table
        """
        query = f"""
        SELECT
            table_name,
            success_percent
        FROM `{self.project_id}.monitoring.data_quality_validations`
        WHERE validation_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 2 HOUR)
        QUALIFY ROW_NUMBER() OVER (PARTITION BY table_name ORDER BY validation_time DESC) = 1
        """

        results = {}
        try:
            for row in self.bq_client.query(query).result():
                results[row.table_name] = row.success_percent

                metric = PipelineMetric(
                    metric_name="data_quality_score",
                    metric_type=MetricType.DATA_QUALITY,
                    value=float(row.success_percent),
                    unit="%",
                    pipeline_name="data_quality",
                    timestamp=datetime.utcnow().isoformat(),
                    labels={
                        "table": row.table_name,
                        "suite": "clinical_suite"
                    }
                )
                self.monitoring_client.write_metric(metric)
        except Exception as e:
            logger.warning(f"Could not fetch quality metrics: {e}")

        return results

    def check_alert_counts(self) -> Dict[str, int]:
        """
        Check clinical alert counts by severity.

        Returns:
            Dictionary of alert counts
        """
        query = f"""
        SELECT
            severity,
            model_name,
            COUNT(*) AS alert_count
        FROM `{self.project_id}.clinical_warehouse.fact_risk_scores`
        WHERE feature_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
            AND alert_triggered = TRUE
        GROUP BY severity, model_name
        """

        results = {}
        try:
            for row in self.bq_client.query(query).result():
                key = f"{row.model_name}_{row.severity}"
                results[key] = row.alert_count

                metric = PipelineMetric(
                    metric_name="alert_count",
                    metric_type=MetricType.THROUGHPUT,
                    value=float(row.alert_count),
                    unit="1",
                    pipeline_name="scoring",
                    timestamp=datetime.utcnow().isoformat(),
                    labels={
                        "severity": row.severity,
                        "model": row.model_name
                    }
                )
                self.monitoring_client.write_metric(metric)
        except Exception as e:
            logger.warning(f"Could not fetch alert counts: {e}")

        return results

    def run_health_check(self) -> Dict[str, Any]:
        """
        Run complete pipeline health check.

        Returns:
            Dictionary of all health metrics
        """
        health_report = {
            "timestamp": datetime.utcnow().isoformat(),
            "streaming_latency": self.check_streaming_latency(),
            "feature_freshness": self.check_feature_freshness(),
            "data_quality": self.check_data_quality(),
            "alert_counts": self.check_alert_counts()
        }

        # Determine overall health status
        issues = []

        # Check latency thresholds
        for data_type, metrics in health_report["streaming_latency"].items():
            if metrics.get("latency_seconds", 0) > 900:  # 15 minutes
                issues.append(f"High latency for {data_type}: {metrics['latency_seconds']}s")

        # Check feature freshness
        for table, minutes in health_report["feature_freshness"].items():
            if minutes and minutes > 240:  # 4 hours
                issues.append(f"Stale features in {table}: {minutes} minutes old")

        # Check data quality
        for table, score in health_report["data_quality"].items():
            if score and score < 90:
                issues.append(f"Low data quality for {table}: {score}%")

        health_report["status"] = "HEALTHY" if not issues else "DEGRADED"
        health_report["issues"] = issues

        return health_report


class AlertManager:
    """
    Manages alert routing and notifications.
    """

    def __init__(self, project_id: str):
        self.project_id = project_id
        self.publisher = pubsub_v1.PublisherClient()
        self.bq_client = bigquery.Client(project=project_id)

    def send_alert(self, alert: PipelineAlert, channels: List[str] = None):
        """
        Send an alert to configured channels.

        Args:
            alert: PipelineAlert to send
            channels: List of notification channels
        """
        if channels is None:
            channels = ["pubsub", "bigquery"]

        if "pubsub" in channels:
            self._send_to_pubsub(alert)

        if "bigquery" in channels:
            self._log_to_bigquery(alert)

        logger.info(f"Alert sent: {alert.alert_id} - {alert.severity.value}")

    def _send_to_pubsub(self, alert: PipelineAlert):
        """Send alert to Pub/Sub topic."""
        topic_path = self.publisher.topic_path(
            self.project_id,
            "pipeline-alerts"
        )

        message = json.dumps(asdict(alert), default=str).encode("utf-8")

        self.publisher.publish(
            topic_path,
            message,
            severity=alert.severity.value,
            pipeline=alert.pipeline_name
        )

    def _log_to_bigquery(self, alert: PipelineAlert):
        """Log alert to BigQuery."""
        table_id = f"{self.project_id}.monitoring.pipeline_alerts"

        row = asdict(alert)
        row["severity"] = alert.severity.value

        errors = self.bq_client.insert_rows_json(table_id, [row])
        if errors:
            logger.error(f"Failed to log alert: {errors}")

    def check_thresholds_and_alert(self, health_report: Dict[str, Any]):
        """
        Check metrics against thresholds and generate alerts.

        Args:
            health_report: Health check results
        """
        # Streaming latency alerts
        for data_type, metrics in health_report.get("streaming_latency", {}).items():
            latency = metrics.get("latency_seconds", 0)

            if latency > 1800:  # 30 minutes - critical
                alert = PipelineAlert(
                    alert_id=f"latency_{data_type}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
                    severity=AlertSeverity.CRITICAL,
                    title=f"Critical: High {data_type} ingestion latency",
                    message=f"Ingestion latency for {data_type} is {latency}s (threshold: 1800s)",
                    pipeline_name="streaming_ingestion",
                    metric_name="ingestion_latency_seconds",
                    current_value=latency,
                    threshold_value=1800,
                    timestamp=datetime.utcnow().isoformat()
                )
                self.send_alert(alert)

            elif latency > 900:  # 15 minutes - warning
                alert = PipelineAlert(
                    alert_id=f"latency_{data_type}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
                    severity=AlertSeverity.WARNING,
                    title=f"Warning: Elevated {data_type} ingestion latency",
                    message=f"Ingestion latency for {data_type} is {latency}s (threshold: 900s)",
                    pipeline_name="streaming_ingestion",
                    metric_name="ingestion_latency_seconds",
                    current_value=latency,
                    threshold_value=900,
                    timestamp=datetime.utcnow().isoformat()
                )
                self.send_alert(alert)

        # Feature freshness alerts
        for table, minutes in health_report.get("feature_freshness", {}).items():
            if minutes and minutes > 360:  # 6 hours - critical
                alert = PipelineAlert(
                    alert_id=f"freshness_{table}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
                    severity=AlertSeverity.CRITICAL,
                    title=f"Critical: Stale ML features in {table}",
                    message=f"Features are {minutes} minutes old (threshold: 360 min)",
                    pipeline_name="feature_pipeline",
                    metric_name="feature_freshness_minutes",
                    current_value=minutes,
                    threshold_value=360,
                    timestamp=datetime.utcnow().isoformat()
                )
                self.send_alert(alert)


def setup_monitoring_infrastructure(project_id: str):
    """
    Set up complete monitoring infrastructure.

    Args:
        project_id: GCP project ID
    """
    monitoring = CloudMonitoringClient(project_id)

    # Create alert policies
    policies = [
        {
            "policy_name": "high_ingestion_latency",
            "display_name": "High Ingestion Latency",
            "metric_filter": f'metric.type="{monitoring.CUSTOM_METRIC_PREFIX}/ingestion_latency_seconds"',
            "threshold": 900,
            "duration_seconds": 300
        },
        {
            "policy_name": "low_data_quality",
            "display_name": "Low Data Quality Score",
            "metric_filter": f'metric.type="{monitoring.CUSTOM_METRIC_PREFIX}/data_quality_score"',
            "threshold": 90,
            "comparison": "COMPARISON_LT",
            "duration_seconds": 600
        },
        {
            "policy_name": "stale_features",
            "display_name": "Stale ML Features",
            "metric_filter": f'metric.type="{monitoring.CUSTOM_METRIC_PREFIX}/feature_freshness_minutes"',
            "threshold": 240,
            "duration_seconds": 300
        }
    ]

    for policy in policies:
        monitoring.create_alert_policy(**policy)

    logger.info("Monitoring infrastructure setup complete")


def run_monitoring_cycle(project_id: str):
    """
    Run a complete monitoring cycle.

    Args:
        project_id: GCP project ID
    """
    monitor = PipelineHealthMonitor(project_id)
    alert_manager = AlertManager(project_id)

    # Run health check
    health_report = monitor.run_health_check()

    # Log health report
    logger.info(f"Health check complete. Status: {health_report['status']}")
    if health_report['issues']:
        for issue in health_report['issues']:
            logger.warning(f"Issue: {issue}")

    # Check thresholds and send alerts
    alert_manager.check_thresholds_and_alert(health_report)

    return health_report


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Pipeline monitoring')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--setup', action='store_true', help='Setup monitoring infrastructure')
    parser.add_argument('--check', action='store_true', help='Run health check')

    args = parser.parse_args()

    if args.setup:
        setup_monitoring_infrastructure(args.project_id)

    if args.check:
        report = run_monitoring_cycle(args.project_id)
        print(json.dumps(report, indent=2, default=str))
