"""
Streaming Data Ingestion Pipeline using Apache Beam / Dataflow
Ingests clinical events from Pub/Sub and writes to BigQuery and Cloud Storage

This pipeline handles:
- Patient vital signs events
- Laboratory results
- Admission/Discharge/Transfer (ADT) events
"""

import json
import logging
from datetime import datetime
from typing import Dict, Any, Optional

import apache_beam as beam
from apache_beam.options.pipeline_options import PipelineOptions, StandardOptions
from apache_beam.io.gcp.bigquery import BigQueryDisposition, WriteToBigQuery
from apache_beam.io.gcp.pubsub import ReadFromPubSub
from apache_beam.transforms.window import FixedWindows, SlidingWindows
from apache_beam.transforms.trigger import AfterWatermark, AfterProcessingTime, AccumulationMode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ClinicalEventPipelineOptions(PipelineOptions):
    """Custom pipeline options for clinical data ingestion."""

    @classmethod
    def _add_argparse_args(cls, parser):
        parser.add_argument(
            '--vitals_topic',
            default='projects/health-care-analytics/topics/clinical-vitals-events',
            help='Pub/Sub topic for vitals events'
        )
        parser.add_argument(
            '--labs_topic',
            default='projects/health-care-analytics/topics/clinical-lab-results',
            help='Pub/Sub topic for lab results'
        )
        parser.add_argument(
            '--admissions_topic',
            default='projects/health-care-analytics/topics/patient-admissions',
            help='Pub/Sub topic for admission events'
        )
        parser.add_argument(
            '--bq_dataset',
            default='clinical_raw',
            help='BigQuery dataset for raw data'
        )
        parser.add_argument(
            '--gcs_bucket',
            default='gs://health-care-raw-data',
            help='GCS bucket for raw data landing'
        )
        parser.add_argument(
            '--window_duration',
            type=int,
            default=300,
            help='Window duration in seconds'
        )


class ParseClinicalEvent(beam.DoFn):
    """Parse and validate incoming clinical events."""

    def __init__(self, event_type: str):
        self.event_type = event_type

    def process(self, element: bytes):
        """Parse JSON message and add processing metadata."""
        try:
            data = json.loads(element.decode('utf-8'))

            # Add ingestion metadata
            data['_ingestion_timestamp'] = datetime.utcnow().isoformat()
            data['_event_type'] = self.event_type
            data['_source_pipeline'] = 'streaming_ingestion'

            # Validate required fields
            if not self._validate_event(data):
                logger.warning(f"Invalid {self.event_type} event: missing required fields")
                yield beam.pvalue.TaggedOutput('invalid', data)
                return

            yield beam.pvalue.TaggedOutput('valid', data)

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            yield beam.pvalue.TaggedOutput('error', {
                'raw_data': element.decode('utf-8', errors='replace'),
                'error': str(e),
                'timestamp': datetime.utcnow().isoformat()
            })

    def _validate_event(self, data: Dict[str, Any]) -> bool:
        """Validate event has required fields based on type."""
        required_fields = {
            'vitals': ['event_id', 'patient_id', 'timestamp'],
            'labs': ['event_id', 'patient_id', 'test_code', 'result_timestamp'],
            'admissions': ['event_id', 'patient_id', 'encounter_id', 'event_type']
        }

        fields = required_fields.get(self.event_type, [])
        return all(field in data and data[field] is not None for field in fields)


class EnrichVitalsEvent(beam.DoFn):
    """Enrich vitals events with derived fields."""

    def process(self, element: Dict[str, Any]):
        """Add derived fields to vitals events."""
        data = element.copy()

        # Calculate MAP (Mean Arterial Pressure) if BP available
        if data.get('bp_systolic') and data.get('bp_diastolic'):
            systolic = data['bp_systolic']
            diastolic = data['bp_diastolic']
            data['map'] = round((systolic + 2 * diastolic) / 3, 2)

        # Calculate shock index if HR and BP available
        if data.get('heart_rate') and data.get('bp_systolic'):
            data['shock_index'] = round(data['heart_rate'] / data['bp_systolic'], 3)

        # Flag abnormal vitals
        data['abnormal_flags'] = []

        if data.get('heart_rate'):
            if data['heart_rate'] < 50 or data['heart_rate'] > 120:
                data['abnormal_flags'].append('heart_rate')

        if data.get('bp_systolic'):
            if data['bp_systolic'] < 90 or data['bp_systolic'] > 180:
                data['abnormal_flags'].append('bp_systolic')

        if data.get('temperature'):
            if data['temperature'] < 96 or data['temperature'] > 101:
                data['abnormal_flags'].append('temperature')

        if data.get('spo2'):
            if data['spo2'] < 92:
                data['abnormal_flags'].append('spo2')

        data['has_abnormal_vitals'] = len(data['abnormal_flags']) > 0

        yield data


class EnrichLabResult(beam.DoFn):
    """Enrich lab results with derived fields."""

    # Common critical value thresholds
    CRITICAL_THRESHOLDS = {
        '2160-0': {'low': 2.5, 'high': 6.5},      # Creatinine
        '2532-0': {'low': None, 'high': 2.0},     # Lactate
        '6690-2': {'low': 2.0, 'high': 30.0},     # WBC
        '777-3': {'low': 50, 'high': None},       # Platelets
        '1975-2': {'low': None, 'high': 12.0},    # Total Bilirubin
        '2823-3': {'low': 2.5, 'high': 6.5},      # Potassium
        '2951-2': {'low': 70, 'high': 400},       # Sodium (glucose actually)
    }

    def process(self, element: Dict[str, Any]):
        """Add derived fields to lab results."""
        data = element.copy()

        # Check for critical values
        test_code = data.get('test_code', '')
        result_value = data.get('result_value')

        if test_code in self.CRITICAL_THRESHOLDS and result_value is not None:
            thresholds = self.CRITICAL_THRESHOLDS[test_code]

            is_critical = False
            if thresholds['low'] is not None and result_value < thresholds['low']:
                is_critical = True
                data['critical_direction'] = 'low'
            elif thresholds['high'] is not None and result_value > thresholds['high']:
                is_critical = True
                data['critical_direction'] = 'high'

            data['is_critical_value'] = is_critical
        else:
            data['is_critical_value'] = data.get('critical_flag', False)

        # Calculate result delta from reference range
        if result_value is not None:
            ref_low = data.get('reference_range_low')
            ref_high = data.get('reference_range_high')

            if ref_low is not None and ref_high is not None:
                ref_mid = (ref_low + ref_high) / 2
                ref_range = ref_high - ref_low
                if ref_range > 0:
                    data['result_z_score'] = round((result_value - ref_mid) / (ref_range / 2), 3)

        yield data


class FormatForBigQuery(beam.DoFn):
    """Format events for BigQuery insertion."""

    def __init__(self, table_name: str):
        self.table_name = table_name

    def process(self, element: Dict[str, Any]):
        """Convert event to BigQuery-compatible format."""
        row = element.copy()

        # Convert timestamp fields
        timestamp_fields = ['timestamp', 'result_timestamp', 'collection_timestamp',
                          'event_timestamp', '_ingestion_timestamp']

        for field in timestamp_fields:
            if field in row and row[field]:
                # Handle both epoch milliseconds and ISO format
                value = row[field]
                if isinstance(value, (int, float)):
                    row[field] = datetime.utcfromtimestamp(value / 1000).isoformat()
                elif isinstance(value, str) and not value.endswith('Z'):
                    row[field] = value

        # Convert lists to JSON strings for BigQuery
        for key, value in row.items():
            if isinstance(value, (list, dict)):
                row[key] = json.dumps(value)

        yield row


def get_bigquery_schema(event_type: str) -> dict:
    """Return BigQuery schema for each event type."""

    schemas = {
        'vitals': {
            'fields': [
                {'name': 'event_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'encounter_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': 'facility_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'unit_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'device_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'heart_rate', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'bp_systolic', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'bp_diastolic', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'temperature', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'respiratory_rate', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'spo2', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'pain_score', 'type': 'INTEGER', 'mode': 'NULLABLE'},
                {'name': 'consciousness_level', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'map', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'shock_index', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'abnormal_flags', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'has_abnormal_vitals', 'type': 'BOOLEAN', 'mode': 'NULLABLE'},
                {'name': 'source_system', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_event_type', 'type': 'STRING', 'mode': 'REQUIRED'},
            ]
        },
        'labs': {
            'fields': [
                {'name': 'event_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'encounter_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'order_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'specimen_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'test_code', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'test_name', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'result_value', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'result_text', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'unit', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'reference_range_low', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'reference_range_high', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'abnormal_flag', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'critical_flag', 'type': 'BOOLEAN', 'mode': 'NULLABLE'},
                {'name': 'is_critical_value', 'type': 'BOOLEAN', 'mode': 'NULLABLE'},
                {'name': 'critical_direction', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'result_z_score', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'collection_timestamp', 'type': 'TIMESTAMP', 'mode': 'NULLABLE'},
                {'name': 'result_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': 'status', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'source_system', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_event_type', 'type': 'STRING', 'mode': 'REQUIRED'},
            ]
        },
        'admissions': {
            'fields': [
                {'name': 'event_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'encounter_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'event_type', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'event_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': 'patient_class', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'admission_type', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'facility_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'unit_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'bed_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'attending_provider_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'primary_diagnosis_code', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'primary_diagnosis_description', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'chief_complaint', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'acuity_level', 'type': 'INTEGER', 'mode': 'NULLABLE'},
                {'name': 'discharge_disposition', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'length_of_stay_hours', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'source_system', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_event_type', 'type': 'STRING', 'mode': 'REQUIRED'},
            ]
        }
    }

    return schemas.get(event_type, schemas['vitals'])


def build_vitals_pipeline(pipeline, options):
    """Build the vitals ingestion pipeline branch."""

    vitals_events = (
        pipeline
        | 'Read Vitals from PubSub' >> ReadFromPubSub(topic=options.vitals_topic)
        | 'Parse Vitals Events' >> beam.ParDo(ParseClinicalEvent('vitals'))
            .with_outputs('valid', 'invalid', 'error')
    )

    # Process valid events
    valid_vitals = (
        vitals_events.valid
        | 'Enrich Vitals' >> beam.ParDo(EnrichVitalsEvent())
        | 'Window Vitals' >> beam.WindowInto(
            FixedWindows(options.window_duration),
            trigger=AfterWatermark(early=AfterProcessingTime(60)),
            accumulation_mode=AccumulationMode.DISCARDING
        )
    )

    # Write to BigQuery
    (
        valid_vitals
        | 'Format Vitals for BQ' >> beam.ParDo(FormatForBigQuery('vitals'))
        | 'Write Vitals to BigQuery' >> WriteToBigQuery(
            table=f'{options.bq_dataset}.raw_vitals',
            schema=get_bigquery_schema('vitals'),
            create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
            write_disposition=BigQueryDisposition.WRITE_APPEND
        )
    )

    # Write errors to dead letter queue
    (
        vitals_events.error
        | 'Write Vitals Errors' >> WriteToBigQuery(
            table=f'{options.bq_dataset}.dead_letter_queue',
            schema={
                'fields': [
                    {'name': 'raw_data', 'type': 'STRING', 'mode': 'NULLABLE'},
                    {'name': 'error', 'type': 'STRING', 'mode': 'NULLABLE'},
                    {'name': 'timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                ]
            },
            create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
            write_disposition=BigQueryDisposition.WRITE_APPEND
        )
    )

    return valid_vitals


def build_labs_pipeline(pipeline, options):
    """Build the labs ingestion pipeline branch."""

    lab_events = (
        pipeline
        | 'Read Labs from PubSub' >> ReadFromPubSub(topic=options.labs_topic)
        | 'Parse Lab Events' >> beam.ParDo(ParseClinicalEvent('labs'))
            .with_outputs('valid', 'invalid', 'error')
    )

    # Process valid events
    valid_labs = (
        lab_events.valid
        | 'Enrich Labs' >> beam.ParDo(EnrichLabResult())
        | 'Window Labs' >> beam.WindowInto(
            FixedWindows(options.window_duration),
            trigger=AfterWatermark(early=AfterProcessingTime(60)),
            accumulation_mode=AccumulationMode.DISCARDING
        )
    )

    # Write to BigQuery
    (
        valid_labs
        | 'Format Labs for BQ' >> beam.ParDo(FormatForBigQuery('labs'))
        | 'Write Labs to BigQuery' >> WriteToBigQuery(
            table=f'{options.bq_dataset}.raw_labs',
            schema=get_bigquery_schema('labs'),
            create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
            write_disposition=BigQueryDisposition.WRITE_APPEND
        )
    )

    return valid_labs


def build_admissions_pipeline(pipeline, options):
    """Build the admissions ingestion pipeline branch."""

    admission_events = (
        pipeline
        | 'Read Admissions from PubSub' >> ReadFromPubSub(topic=options.admissions_topic)
        | 'Parse Admission Events' >> beam.ParDo(ParseClinicalEvent('admissions'))
            .with_outputs('valid', 'invalid', 'error')
    )

    # Process valid events
    valid_admissions = (
        admission_events.valid
        | 'Window Admissions' >> beam.WindowInto(
            FixedWindows(options.window_duration),
            trigger=AfterWatermark(early=AfterProcessingTime(60)),
            accumulation_mode=AccumulationMode.DISCARDING
        )
    )

    # Write to BigQuery
    (
        valid_admissions
        | 'Format Admissions for BQ' >> beam.ParDo(FormatForBigQuery('admissions'))
        | 'Write Admissions to BigQuery' >> WriteToBigQuery(
            table=f'{options.bq_dataset}.raw_admissions',
            schema=get_bigquery_schema('admissions'),
            create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
            write_disposition=BigQueryDisposition.WRITE_APPEND
        )
    )

    return valid_admissions


def run_pipeline():
    """Main entry point for the streaming pipeline."""

    pipeline_options = ClinicalEventPipelineOptions()
    pipeline_options.view_as(StandardOptions).streaming = True

    with beam.Pipeline(options=pipeline_options) as pipeline:
        options = pipeline_options.view_as(ClinicalEventPipelineOptions)

        # Build parallel ingestion branches
        vitals = build_vitals_pipeline(pipeline, options)
        labs = build_labs_pipeline(pipeline, options)
        admissions = build_admissions_pipeline(pipeline, options)

        logger.info("Streaming pipeline started successfully")


if __name__ == '__main__':
    run_pipeline()
