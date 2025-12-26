"""
Real-Time Risk Scoring Pipeline
Performs inference on streaming clinical events and publishes risk scores

This module:
- Consumes clinical events from Pub/Sub
- Fetches current features for patients
- Invokes ML model endpoints for predictions
- Publishes risk scores and triggers alerts
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import concurrent.futures

import apache_beam as beam
from apache_beam.options.pipeline_options import PipelineOptions, StandardOptions
from apache_beam.io.gcp.pubsub import ReadFromPubSub, WriteToPubSub
from apache_beam.transforms.window import FixedWindows
from apache_beam.transforms.trigger import AfterWatermark, AfterProcessingTime, AccumulationMode

from google.cloud import bigquery
from google.cloud import aiplatform
from google.cloud.aiplatform import Endpoint
from google.cloud import pubsub_v1

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RiskScore:
    """Patient risk score result."""
    patient_id: str
    encounter_id: str
    model_name: str
    score: float
    risk_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    confidence: float
    contributing_factors: List[str]
    timestamp: str
    feature_freshness_minutes: int
    alert_triggered: bool
    alert_message: Optional[str] = None


@dataclass
class AlertMessage:
    """Clinical alert message."""
    alert_id: str
    patient_id: str
    encounter_id: str
    alert_type: str
    severity: str
    risk_score: float
    message: str
    recommended_actions: List[str]
    timestamp: str
    acknowledged: bool = False


class RiskScoringPipelineOptions(PipelineOptions):
    """Custom pipeline options for real-time scoring."""

    @classmethod
    def _add_argparse_args(cls, parser):
        parser.add_argument(
            '--events_subscription',
            default='projects/health-care-analytics/subscriptions/clinical-events-scoring-sub',
            help='Pub/Sub subscription for clinical events'
        )
        parser.add_argument(
            '--scores_topic',
            default='projects/health-care-analytics/topics/patient-risk-scores',
            help='Pub/Sub topic for risk scores'
        )
        parser.add_argument(
            '--alerts_topic',
            default='projects/health-care-analytics/topics/clinical-alerts',
            help='Pub/Sub topic for clinical alerts'
        )
        parser.add_argument(
            '--project_id',
            required=True,
            help='GCP project ID'
        )
        parser.add_argument(
            '--region',
            default='us-central1',
            help='GCP region for Vertex AI'
        )
        parser.add_argument(
            '--feature_table',
            default='feature_store.ml_features',
            help='BigQuery table with ML features'
        )


class FeatureFetcher:
    """
    Fetches real-time features for patients from BigQuery.
    Uses caching for performance optimization.
    """

    def __init__(self, project_id: str, feature_table: str):
        self.project_id = project_id
        self.feature_table = feature_table
        self.client = bigquery.Client(project=project_id)
        self._cache = {}
        self._cache_ttl_seconds = 60  # Cache features for 60 seconds

    def get_patient_features(self, patient_id: str, encounter_id: str) -> Optional[Dict[str, Any]]:
        """
        Fetch current features for a patient.

        Args:
            patient_id: Patient identifier
            encounter_id: Encounter identifier

        Returns:
            Dictionary of features or None if not found
        """
        cache_key = f"{patient_id}_{encounter_id}"

        # Check cache
        if cache_key in self._cache:
            cached_time, features = self._cache[cache_key]
            if (datetime.utcnow() - cached_time).seconds < self._cache_ttl_seconds:
                return features

        # Query BigQuery
        query = f"""
        SELECT *
        FROM `{self.project_id}.{self.feature_table}`
        WHERE patient_id = @patient_id
            AND encounter_id = @encounter_id
        ORDER BY feature_timestamp DESC
        LIMIT 1
        """

        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("patient_id", "STRING", patient_id),
                bigquery.ScalarQueryParameter("encounter_id", "STRING", encounter_id),
            ]
        )

        try:
            results = self.client.query(query, job_config=job_config).result()
            rows = list(results)

            if rows:
                features = dict(rows[0].items())
                self._cache[cache_key] = (datetime.utcnow(), features)
                return features
            return None

        except Exception as e:
            logger.error(f"Error fetching features for {patient_id}: {e}")
            return None

    def get_batch_features(self, patient_encounters: List[tuple]) -> Dict[str, Dict[str, Any]]:
        """
        Fetch features for multiple patients in batch.

        Args:
            patient_encounters: List of (patient_id, encounter_id) tuples

        Returns:
            Dictionary mapping patient_encounter key to features
        """
        if not patient_encounters:
            return {}

        # Build query for batch lookup
        conditions = " OR ".join([
            f"(patient_id = '{p}' AND encounter_id = '{e}')"
            for p, e in patient_encounters
        ])

        query = f"""
        SELECT *
        FROM `{self.project_id}.{self.feature_table}`
        WHERE {conditions}
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY patient_id, encounter_id
            ORDER BY feature_timestamp DESC
        ) = 1
        """

        try:
            results = self.client.query(query).result()

            features_dict = {}
            for row in results:
                features = dict(row.items())
                key = f"{features['patient_id']}_{features['encounter_id']}"
                features_dict[key] = features
                self._cache[key] = (datetime.utcnow(), features)

            return features_dict

        except Exception as e:
            logger.error(f"Error fetching batch features: {e}")
            return {}


class ModelPredictor:
    """
    Invokes Vertex AI endpoints for risk predictions.
    Handles multiple model endpoints.
    """

    RISK_THRESHOLDS = {
        'sepsis_risk': {'low': 0.3, 'medium': 0.6, 'high': 0.8},
        'icu_transfer': {'low': 0.25, 'medium': 0.5, 'high': 0.75},
        'deterioration': {'low': 0.2, 'medium': 0.5, 'high': 0.7}
    }

    def __init__(self, project_id: str, region: str):
        self.project_id = project_id
        self.region = region
        aiplatform.init(project=project_id, location=region)
        self._endpoints = {}

    def _get_endpoint(self, model_name: str) -> Optional[Endpoint]:
        """Get or create endpoint reference."""
        if model_name not in self._endpoints:
            endpoint_name = f"clinical-{model_name}-endpoint"
            endpoints = aiplatform.Endpoint.list(
                filter=f'display_name="{endpoint_name}"'
            )
            if endpoints:
                self._endpoints[model_name] = endpoints[0]
            else:
                logger.warning(f"Endpoint not found: {endpoint_name}")
                return None

        return self._endpoints.get(model_name)

    def predict(
        self,
        model_name: str,
        features: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Get prediction from model endpoint.

        Args:
            model_name: Name of the model
            features: Patient features

        Returns:
            Prediction result with score and metadata
        """
        endpoint = self._get_endpoint(model_name)
        if not endpoint:
            return None

        try:
            # Prepare input features (exclude non-feature columns)
            exclude_cols = {'patient_id', 'encounter_id', 'feature_timestamp',
                          'feature_batch_id', 'high_risk_flag', 'organ_failure_score',
                          'minutes_since_last_observation'}

            input_features = {k: v for k, v in features.items()
                            if k not in exclude_cols and v is not None}

            # Handle missing values
            for k, v in input_features.items():
                if v is None or (isinstance(v, float) and (v != v)):  # NaN check
                    input_features[k] = 0.0

            # Invoke endpoint
            response = endpoint.predict(instances=[input_features])

            if response.predictions:
                # XGBoost returns probability for positive class
                prediction = response.predictions[0]

                if isinstance(prediction, list):
                    score = prediction[1] if len(prediction) > 1 else prediction[0]
                else:
                    score = float(prediction)

                return {
                    'score': score,
                    'model_name': model_name,
                    'prediction_timestamp': datetime.utcnow().isoformat()
                }

            return None

        except Exception as e:
            logger.error(f"Prediction error for {model_name}: {e}")
            return None

    def predict_all_models(
        self,
        features: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get predictions from all risk models.

        Args:
            features: Patient features

        Returns:
            Dictionary of predictions by model name
        """
        results = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_to_model = {
                executor.submit(self.predict, model, features): model
                for model in ['sepsis_risk', 'icu_transfer', 'deterioration']
            }

            for future in concurrent.futures.as_completed(future_to_model):
                model = future_to_model[future]
                try:
                    result = future.result()
                    if result:
                        results[model] = result
                except Exception as e:
                    logger.error(f"Error getting prediction for {model}: {e}")

        return results

    def get_risk_level(self, model_name: str, score: float) -> str:
        """Determine risk level based on score and thresholds."""
        thresholds = self.RISK_THRESHOLDS.get(model_name, {})

        if score >= thresholds.get('high', 0.8):
            return 'CRITICAL'
        elif score >= thresholds.get('medium', 0.6):
            return 'HIGH'
        elif score >= thresholds.get('low', 0.3):
            return 'MEDIUM'
        else:
            return 'LOW'


class AlertGenerator:
    """
    Generates clinical alerts based on risk scores.
    Implements alert rules and notifications.
    """

    ALERT_RULES = {
        'sepsis_risk': {
            'critical_threshold': 0.8,
            'high_threshold': 0.6,
            'message_template': "High sepsis risk detected. Score: {score:.2f}",
            'recommended_actions': [
                "Review vital signs and lab trends",
                "Consider sepsis bundle initiation",
                "Assess for source of infection",
                "Evaluate fluid resuscitation needs"
            ]
        },
        'icu_transfer': {
            'critical_threshold': 0.75,
            'high_threshold': 0.5,
            'message_template': "Elevated ICU transfer risk. Score: {score:.2f}",
            'recommended_actions': [
                "Evaluate current level of care",
                "Review vital sign stability",
                "Assess respiratory status",
                "Consider early ICU consultation"
            ]
        },
        'deterioration': {
            'critical_threshold': 0.7,
            'high_threshold': 0.5,
            'message_template': "Patient deterioration risk elevated. Score: {score:.2f}",
            'recommended_actions': [
                "Increase monitoring frequency",
                "Review recent clinical changes",
                "Evaluate need for rapid response",
                "Document clinical assessment"
            ]
        }
    }

    def __init__(self, project_id: str, alerts_topic: str):
        self.project_id = project_id
        self.alerts_topic = alerts_topic
        self.publisher = pubsub_v1.PublisherClient()

    def should_alert(self, model_name: str, score: float) -> bool:
        """Determine if an alert should be triggered."""
        rules = self.ALERT_RULES.get(model_name, {})
        return score >= rules.get('high_threshold', 0.6)

    def generate_alert(
        self,
        patient_id: str,
        encounter_id: str,
        model_name: str,
        score: float,
        contributing_factors: List[str]
    ) -> Optional[AlertMessage]:
        """
        Generate an alert message for high-risk patients.

        Args:
            patient_id: Patient identifier
            encounter_id: Encounter identifier
            model_name: Risk model name
            score: Risk score
            contributing_factors: Top features contributing to risk

        Returns:
            AlertMessage if alert should be triggered
        """
        if not self.should_alert(model_name, score):
            return None

        rules = self.ALERT_RULES.get(model_name, {})

        severity = 'CRITICAL' if score >= rules.get('critical_threshold', 0.8) else 'HIGH'

        alert = AlertMessage(
            alert_id=f"{patient_id}_{model_name}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            patient_id=patient_id,
            encounter_id=encounter_id,
            alert_type=model_name.upper(),
            severity=severity,
            risk_score=score,
            message=rules['message_template'].format(score=score),
            recommended_actions=rules['recommended_actions'],
            timestamp=datetime.utcnow().isoformat()
        )

        return alert

    def publish_alert(self, alert: AlertMessage):
        """Publish alert to Pub/Sub topic."""
        try:
            topic_path = self.publisher.topic_path(self.project_id, self.alerts_topic.split('/')[-1])
            message = json.dumps(asdict(alert)).encode('utf-8')

            future = self.publisher.publish(
                topic_path,
                message,
                patient_id=alert.patient_id,
                severity=alert.severity,
                alert_type=alert.alert_type
            )
            future.result()

            logger.info(f"Alert published for patient {alert.patient_id}: {alert.alert_type}")

        except Exception as e:
            logger.error(f"Failed to publish alert: {e}")


class ScorePatient(beam.DoFn):
    """
    Apache Beam DoFn for scoring patients.
    Combines feature fetching, prediction, and alert generation.
    """

    def __init__(self, project_id: str, region: str, feature_table: str, alerts_topic: str):
        self.project_id = project_id
        self.region = region
        self.feature_table = feature_table
        self.alerts_topic = alerts_topic
        self._feature_fetcher = None
        self._predictor = None
        self._alert_generator = None

    def setup(self):
        """Initialize clients on worker."""
        self._feature_fetcher = FeatureFetcher(self.project_id, self.feature_table)
        self._predictor = ModelPredictor(self.project_id, self.region)
        self._alert_generator = AlertGenerator(self.project_id, self.alerts_topic)

    def process(self, element: bytes):
        """Process a clinical event and generate risk scores."""
        try:
            event = json.loads(element.decode('utf-8'))
            patient_id = event.get('patient_id')
            encounter_id = event.get('encounter_id')

            if not patient_id or not encounter_id:
                logger.warning("Missing patient_id or encounter_id in event")
                return

            # Fetch features
            features = self._feature_fetcher.get_patient_features(patient_id, encounter_id)
            if not features:
                logger.warning(f"No features found for patient {patient_id}")
                return

            # Get feature freshness
            feature_timestamp = features.get('feature_timestamp')
            if feature_timestamp:
                freshness_minutes = int(
                    (datetime.utcnow() - datetime.fromisoformat(str(feature_timestamp).replace('Z', ''))).seconds / 60
                )
            else:
                freshness_minutes = 999

            # Get predictions from all models
            predictions = self._predictor.predict_all_models(features)

            # Generate risk scores and alerts for each model
            for model_name, prediction in predictions.items():
                score = prediction['score']
                risk_level = self._predictor.get_risk_level(model_name, score)

                # Get contributing factors (top features with high values)
                contributing_factors = self._get_contributing_factors(features, model_name)

                # Check for alert
                alert = self._alert_generator.generate_alert(
                    patient_id, encounter_id, model_name, score, contributing_factors
                )

                alert_triggered = alert is not None
                if alert_triggered:
                    self._alert_generator.publish_alert(alert)

                # Create risk score result
                risk_score = RiskScore(
                    patient_id=patient_id,
                    encounter_id=encounter_id,
                    model_name=model_name,
                    score=score,
                    risk_level=risk_level,
                    confidence=0.85,  # Would calculate from model
                    contributing_factors=contributing_factors,
                    timestamp=datetime.utcnow().isoformat(),
                    feature_freshness_minutes=freshness_minutes,
                    alert_triggered=alert_triggered,
                    alert_message=alert.message if alert else None
                )

                yield json.dumps(asdict(risk_score)).encode('utf-8')

        except Exception as e:
            logger.error(f"Error processing event: {e}")

    def _get_contributing_factors(
        self,
        features: Dict[str, Any],
        model_name: str
    ) -> List[str]:
        """Identify top contributing factors based on feature values."""
        # Simplified logic - in production would use SHAP values
        critical_features = {
            'sepsis_risk': [
                ('lactate_latest', 2.0, 'Elevated lactate'),
                ('wbc_latest', 12.0, 'Elevated WBC'),
                ('temp_max_24h', 100.4, 'Fever present'),
                ('sirs_criteria_count', 2, 'Multiple SIRS criteria'),
                ('has_critical_vitals', 1, 'Critical vital signs'),
            ],
            'icu_transfer': [
                ('shock_index_max_24h', 1.0, 'Elevated shock index'),
                ('map_min_24h', 65, 'Low MAP'),
                ('spo2_min_24h', 92, 'Low oxygen saturation'),
                ('organ_failure_score', 2, 'Multiple organ dysfunction'),
            ],
            'deterioration': [
                ('hr_trend_24h', 0.1, 'Heart rate trending up'),
                ('sbp_trend_24h', -0.1, 'Blood pressure declining'),
                ('total_abnormal_24h', 3, 'Multiple abnormal vitals'),
                ('critical_labs_24h', 1, 'Critical lab values'),
            ]
        }

        factors = []
        for feature, threshold, description in critical_features.get(model_name, []):
            value = features.get(feature)
            if value is not None:
                if isinstance(threshold, (int, float)):
                    if (threshold > 0 and value >= threshold) or (threshold < 0 and value <= threshold):
                        factors.append(description)
                elif value:
                    factors.append(description)

        return factors[:5]  # Return top 5


def build_scoring_pipeline():
    """Build and run the real-time scoring pipeline."""

    options = RiskScoringPipelineOptions()
    options.view_as(StandardOptions).streaming = True

    with beam.Pipeline(options=options) as pipeline:
        opts = options.view_as(RiskScoringPipelineOptions)

        # Read clinical events
        events = (
            pipeline
            | 'Read Events' >> ReadFromPubSub(subscription=opts.events_subscription)
            | 'Window' >> beam.WindowInto(
                FixedWindows(60),  # 1-minute windows
                trigger=AfterWatermark(early=AfterProcessingTime(10)),
                accumulation_mode=AccumulationMode.DISCARDING
            )
        )

        # Score patients
        scores = (
            events
            | 'Score Patients' >> beam.ParDo(
                ScorePatient(
                    opts.project_id,
                    opts.region,
                    opts.feature_table,
                    opts.alerts_topic
                )
            )
        )

        # Write scores to Pub/Sub
        (
            scores
            | 'Write Scores' >> WriteToPubSub(topic=opts.scores_topic)
        )


class BatchScorer:
    """
    Batch scoring for all active patients.
    Used for periodic risk assessment updates.
    """

    def __init__(self, project_id: str, region: str):
        self.project_id = project_id
        self.region = region
        self.bq_client = bigquery.Client(project=project_id)
        self.predictor = ModelPredictor(project_id, region)
        self.alert_generator = AlertGenerator(
            project_id,
            f"projects/{project_id}/topics/clinical-alerts"
        )

    def score_all_active_patients(self) -> List[RiskScore]:
        """Score all currently active inpatients."""

        # Get features for all active patients
        query = f"""
        SELECT *
        FROM `{self.project_id}.feature_store.ml_features`
        WHERE feature_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
        """

        df = self.bq_client.query(query).to_dataframe()
        logger.info(f"Scoring {len(df)} active patients")

        all_scores = []

        for _, row in df.iterrows():
            features = row.to_dict()
            patient_id = features['patient_id']
            encounter_id = features['encounter_id']

            # Get predictions
            predictions = self.predictor.predict_all_models(features)

            for model_name, prediction in predictions.items():
                score = prediction['score']
                risk_level = self.predictor.get_risk_level(model_name, score)

                risk_score = RiskScore(
                    patient_id=patient_id,
                    encounter_id=encounter_id,
                    model_name=model_name,
                    score=score,
                    risk_level=risk_level,
                    confidence=0.85,
                    contributing_factors=[],
                    timestamp=datetime.utcnow().isoformat(),
                    feature_freshness_minutes=0,
                    alert_triggered=False
                )
                all_scores.append(risk_score)

                # Generate alert if needed
                if self.alert_generator.should_alert(model_name, score):
                    alert = self.alert_generator.generate_alert(
                        patient_id, encounter_id, model_name, score, []
                    )
                    if alert:
                        self.alert_generator.publish_alert(alert)
                        risk_score.alert_triggered = True

        return all_scores

    def save_scores_to_bigquery(self, scores: List[RiskScore]):
        """Save risk scores to BigQuery."""

        rows = [asdict(s) for s in scores]

        table_id = f"{self.project_id}.clinical_warehouse.fact_risk_scores"

        errors = self.bq_client.insert_rows_json(table_id, rows)
        if errors:
            logger.error(f"Errors inserting scores: {errors}")
        else:
            logger.info(f"Inserted {len(rows)} risk scores")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run real-time scoring pipeline')
    parser.add_argument('--mode', choices=['streaming', 'batch'], default='streaming')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--region', default='us-central1', help='GCP region')

    args = parser.parse_args()

    if args.mode == 'streaming':
        build_scoring_pipeline()
    else:
        scorer = BatchScorer(args.project_id, args.region)
        scores = scorer.score_all_active_patients()
        scorer.save_scores_to_bigquery(scores)
        print(f"Scored {len(scores)} patient-model combinations")
