"""
Batch Data Ingestion Pipeline using Apache Beam / Dataflow
Ingests historical and operational data from Cloud Storage to BigQuery

This pipeline handles:
- Historical EHR data backfill
- Operational data (billing, scheduling)
- Periodic data refreshes
"""

import json
import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional

import apache_beam as beam
from apache_beam.options.pipeline_options import PipelineOptions, GoogleCloudOptions
from apache_beam.io.gcp.bigquery import BigQueryDisposition, WriteToBigQuery
from apache_beam.io import ReadFromParquet, ReadFromAvro, ReadFromText
from apache_beam.io.filesystems import FileSystems

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BatchPipelineOptions(PipelineOptions):
    """Custom pipeline options for batch ingestion."""

    @classmethod
    def _add_argparse_args(cls, parser):
        parser.add_argument(
            '--input_path',
            required=True,
            help='GCS path to input data (supports wildcards)'
        )
        parser.add_argument(
            '--input_format',
            default='parquet',
            choices=['parquet', 'avro', 'json', 'csv'],
            help='Input file format'
        )
        parser.add_argument(
            '--data_type',
            required=True,
            choices=['vitals', 'labs', 'admissions', 'billing', 'scheduling', 'demographics'],
            help='Type of data being ingested'
        )
        parser.add_argument(
            '--bq_dataset',
            default='clinical_raw',
            help='BigQuery dataset for output'
        )
        parser.add_argument(
            '--bq_table',
            help='BigQuery table name (defaults to raw_{data_type})'
        )
        parser.add_argument(
            '--partition_field',
            default='_ingestion_date',
            help='Field to use for table partitioning'
        )
        parser.add_argument(
            '--write_disposition',
            default='WRITE_APPEND',
            choices=['WRITE_APPEND', 'WRITE_TRUNCATE', 'WRITE_EMPTY'],
            help='BigQuery write disposition'
        )
        parser.add_argument(
            '--date_filter',
            help='Filter data by date (YYYY-MM-DD format)'
        )


class ValidateAndClean(beam.DoFn):
    """Validate and clean incoming records."""

    def __init__(self, data_type: str):
        self.data_type = data_type
        self._validation_rules = {
            'vitals': self._validate_vitals,
            'labs': self._validate_labs,
            'admissions': self._validate_admissions,
            'billing': self._validate_billing,
            'scheduling': self._validate_scheduling,
            'demographics': self._validate_demographics,
        }

    def process(self, element: Dict[str, Any]):
        """Validate and clean a single record."""
        try:
            # Add ingestion metadata
            element['_ingestion_timestamp'] = datetime.utcnow().isoformat()
            element['_ingestion_date'] = datetime.utcnow().strftime('%Y-%m-%d')
            element['_source_pipeline'] = 'batch_ingestion'

            # Apply validation
            validator = self._validation_rules.get(self.data_type)
            if validator:
                is_valid, errors = validator(element)
                if not is_valid:
                    element['_validation_errors'] = errors
                    yield beam.pvalue.TaggedOutput('invalid', element)
                    return

            # Clean data
            cleaned = self._clean_record(element)
            yield beam.pvalue.TaggedOutput('valid', cleaned)

        except Exception as e:
            logger.error(f"Error processing record: {e}")
            element['_processing_error'] = str(e)
            yield beam.pvalue.TaggedOutput('error', element)

    def _validate_vitals(self, record: Dict) -> tuple:
        """Validate vitals record."""
        errors = []

        if not record.get('patient_id'):
            errors.append('Missing patient_id')
        if not record.get('timestamp') and not record.get('measurement_datetime'):
            errors.append('Missing timestamp')

        # Range validation
        if record.get('heart_rate'):
            hr = record['heart_rate']
            if not (20 <= hr <= 300):
                errors.append(f'Invalid heart_rate: {hr}')

        if record.get('spo2'):
            spo2 = record['spo2']
            if not (0 <= spo2 <= 100):
                errors.append(f'Invalid spo2: {spo2}')

        return len(errors) == 0, errors

    def _validate_labs(self, record: Dict) -> tuple:
        """Validate lab result record."""
        errors = []

        if not record.get('patient_id'):
            errors.append('Missing patient_id')
        if not record.get('test_code'):
            errors.append('Missing test_code')
        if not record.get('result_timestamp') and not record.get('result_datetime'):
            errors.append('Missing result_timestamp')

        return len(errors) == 0, errors

    def _validate_admissions(self, record: Dict) -> tuple:
        """Validate admission record."""
        errors = []

        if not record.get('patient_id'):
            errors.append('Missing patient_id')
        if not record.get('encounter_id'):
            errors.append('Missing encounter_id')

        return len(errors) == 0, errors

    def _validate_billing(self, record: Dict) -> tuple:
        """Validate billing record."""
        errors = []

        if not record.get('patient_id') and not record.get('account_id'):
            errors.append('Missing patient_id or account_id')
        if not record.get('encounter_id'):
            errors.append('Missing encounter_id')

        return len(errors) == 0, errors

    def _validate_scheduling(self, record: Dict) -> tuple:
        """Validate scheduling record."""
        errors = []

        if not record.get('patient_id'):
            errors.append('Missing patient_id')
        if not record.get('appointment_datetime') and not record.get('scheduled_time'):
            errors.append('Missing appointment_datetime')

        return len(errors) == 0, errors

    def _validate_demographics(self, record: Dict) -> tuple:
        """Validate demographics record."""
        errors = []

        if not record.get('patient_id'):
            errors.append('Missing patient_id')

        return len(errors) == 0, errors

    def _clean_record(self, record: Dict) -> Dict:
        """Clean and normalize record fields."""
        cleaned = record.copy()

        # Standardize null values
        for key, value in cleaned.items():
            if value in ['', 'NULL', 'null', 'None', 'N/A', 'NA']:
                cleaned[key] = None

        # Normalize patient_id format
        if cleaned.get('patient_id'):
            cleaned['patient_id'] = str(cleaned['patient_id']).strip().upper()

        # Normalize timestamp fields
        timestamp_fields = ['timestamp', 'measurement_datetime', 'result_timestamp',
                          'event_timestamp', 'appointment_datetime', 'scheduled_time']
        for field in timestamp_fields:
            if field in cleaned and cleaned[field]:
                cleaned[field] = self._normalize_timestamp(cleaned[field])

        return cleaned

    def _normalize_timestamp(self, value) -> Optional[str]:
        """Normalize various timestamp formats to ISO format."""
        if value is None:
            return None

        if isinstance(value, (int, float)):
            # Assume epoch milliseconds
            return datetime.utcfromtimestamp(value / 1000).isoformat()

        if isinstance(value, str):
            # Try common formats
            formats = [
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%dT%H:%M:%S',
                '%Y-%m-%dT%H:%M:%SZ',
                '%Y-%m-%dT%H:%M:%S.%f',
                '%Y-%m-%dT%H:%M:%S.%fZ',
                '%m/%d/%Y %H:%M:%S',
                '%d-%m-%Y %H:%M:%S',
            ]

            for fmt in formats:
                try:
                    dt = datetime.strptime(value, fmt)
                    return dt.isoformat()
                except ValueError:
                    continue

            # Return as-is if no format matches
            return value

        return str(value)


class DeduplicateRecords(beam.DoFn):
    """Deduplicate records based on composite key."""

    def __init__(self, key_fields: List[str]):
        self.key_fields = key_fields

    def process(self, element: tuple):
        """Process grouped records and emit the latest."""
        key, records = element
        records_list = list(records)

        if len(records_list) == 1:
            yield records_list[0]
        else:
            # Sort by ingestion timestamp and take the latest
            sorted_records = sorted(
                records_list,
                key=lambda x: x.get('_ingestion_timestamp', ''),
                reverse=True
            )
            yield sorted_records[0]


def get_dedup_key_fields(data_type: str) -> List[str]:
    """Get key fields for deduplication based on data type."""
    key_fields = {
        'vitals': ['patient_id', 'timestamp', 'source_system'],
        'labs': ['patient_id', 'test_code', 'result_timestamp', 'specimen_id'],
        'admissions': ['patient_id', 'encounter_id', 'event_type', 'event_timestamp'],
        'billing': ['encounter_id', 'charge_code', 'service_date'],
        'scheduling': ['patient_id', 'appointment_id'],
        'demographics': ['patient_id'],
    }
    return key_fields.get(data_type, ['patient_id'])


def get_bigquery_schema_for_batch(data_type: str) -> dict:
    """Return BigQuery schema for batch data types."""

    schemas = {
        'demographics': {
            'fields': [
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'mrn', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'first_name', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'last_name', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'date_of_birth', 'type': 'DATE', 'mode': 'NULLABLE'},
                {'name': 'gender', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'race', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'ethnicity', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'language', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'marital_status', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'address_line1', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'city', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'state', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'zip_code', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'phone', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'email', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'emergency_contact_name', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'emergency_contact_phone', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'primary_care_provider_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'insurance_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'is_deceased', 'type': 'BOOLEAN', 'mode': 'NULLABLE'},
                {'name': 'death_date', 'type': 'DATE', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_ingestion_date', 'type': 'DATE', 'mode': 'REQUIRED'},
                {'name': '_source_pipeline', 'type': 'STRING', 'mode': 'NULLABLE'},
            ]
        },
        'billing': {
            'fields': [
                {'name': 'billing_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'encounter_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'account_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'charge_code', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'charge_description', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'cpt_code', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'icd10_codes', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'drg_code', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'service_date', 'type': 'DATE', 'mode': 'NULLABLE'},
                {'name': 'quantity', 'type': 'INTEGER', 'mode': 'NULLABLE'},
                {'name': 'unit_price', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'total_charge', 'type': 'FLOAT', 'mode': 'NULLABLE'},
                {'name': 'payer_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'payer_name', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'payment_status', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_ingestion_date', 'type': 'DATE', 'mode': 'REQUIRED'},
                {'name': '_source_pipeline', 'type': 'STRING', 'mode': 'NULLABLE'},
            ]
        },
        'scheduling': {
            'fields': [
                {'name': 'appointment_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'patient_id', 'type': 'STRING', 'mode': 'REQUIRED'},
                {'name': 'provider_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'facility_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'department_id', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'appointment_type', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'appointment_datetime', 'type': 'TIMESTAMP', 'mode': 'NULLABLE'},
                {'name': 'duration_minutes', 'type': 'INTEGER', 'mode': 'NULLABLE'},
                {'name': 'status', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'check_in_time', 'type': 'TIMESTAMP', 'mode': 'NULLABLE'},
                {'name': 'check_out_time', 'type': 'TIMESTAMP', 'mode': 'NULLABLE'},
                {'name': 'no_show', 'type': 'BOOLEAN', 'mode': 'NULLABLE'},
                {'name': 'cancellation_reason', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': 'visit_reason', 'type': 'STRING', 'mode': 'NULLABLE'},
                {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                {'name': '_ingestion_date', 'type': 'DATE', 'mode': 'REQUIRED'},
                {'name': '_source_pipeline', 'type': 'STRING', 'mode': 'NULLABLE'},
            ]
        }
    }

    # Import schemas from streaming pipeline for common types
    from src.ingestion.streaming_pipeline import get_bigquery_schema

    if data_type in schemas:
        return schemas[data_type]
    else:
        # Use streaming schema as base and add batch-specific fields
        base_schema = get_bigquery_schema(data_type)
        base_schema['fields'].append({
            'name': '_ingestion_date', 'type': 'DATE', 'mode': 'REQUIRED'
        })
        return base_schema


def read_input_data(pipeline, options):
    """Read input data based on format."""

    if options.input_format == 'parquet':
        return (
            pipeline
            | 'Read Parquet' >> ReadFromParquet(options.input_path)
        )
    elif options.input_format == 'avro':
        return (
            pipeline
            | 'Read Avro' >> ReadFromAvro(options.input_path)
        )
    elif options.input_format == 'json':
        return (
            pipeline
            | 'Read JSON Files' >> ReadFromText(options.input_path)
            | 'Parse JSON' >> beam.Map(json.loads)
        )
    elif options.input_format == 'csv':
        # For CSV, we need custom parsing
        return (
            pipeline
            | 'Read CSV Files' >> ReadFromText(options.input_path, skip_header_lines=1)
            | 'Parse CSV' >> beam.ParDo(ParseCSV(options.data_type))
        )


class ParseCSV(beam.DoFn):
    """Parse CSV records based on data type."""

    def __init__(self, data_type: str):
        self.data_type = data_type

    def process(self, line: str):
        """Parse a CSV line into a dictionary."""
        # Define column mappings for each data type
        columns = {
            'vitals': ['event_id', 'patient_id', 'encounter_id', 'timestamp',
                      'heart_rate', 'bp_systolic', 'bp_diastolic', 'temperature',
                      'respiratory_rate', 'spo2', 'source_system'],
            'labs': ['event_id', 'patient_id', 'encounter_id', 'test_code',
                    'test_name', 'result_value', 'unit', 'result_timestamp',
                    'abnormal_flag', 'source_system'],
            'demographics': ['patient_id', 'mrn', 'first_name', 'last_name',
                           'date_of_birth', 'gender', 'race', 'ethnicity',
                           'address_line1', 'city', 'state', 'zip_code'],
        }

        cols = columns.get(self.data_type, [])
        values = line.split(',')

        record = {}
        for i, col in enumerate(cols):
            if i < len(values):
                record[col] = values[i].strip().strip('"')

        yield record


def run_batch_pipeline():
    """Main entry point for the batch pipeline."""

    pipeline_options = BatchPipelineOptions()
    options = pipeline_options.view_as(BatchPipelineOptions)

    # Determine output table
    bq_table = options.bq_table or f'raw_{options.data_type}'
    full_table = f'{options.bq_dataset}.{bq_table}'

    # Set write disposition
    write_disposition = {
        'WRITE_APPEND': BigQueryDisposition.WRITE_APPEND,
        'WRITE_TRUNCATE': BigQueryDisposition.WRITE_TRUNCATE,
        'WRITE_EMPTY': BigQueryDisposition.WRITE_EMPTY,
    }.get(options.write_disposition, BigQueryDisposition.WRITE_APPEND)

    with beam.Pipeline(options=pipeline_options) as pipeline:
        # Read and validate data
        raw_data = read_input_data(pipeline, options)

        validated = (
            raw_data
            | 'Validate and Clean' >> beam.ParDo(ValidateAndClean(options.data_type))
                .with_outputs('valid', 'invalid', 'error')
        )

        # Deduplicate valid records
        key_fields = get_dedup_key_fields(options.data_type)

        deduped = (
            validated.valid
            | 'Create Dedup Key' >> beam.Map(
                lambda x: (tuple(x.get(f, '') for f in key_fields), x)
            )
            | 'Group by Key' >> beam.GroupByKey()
            | 'Deduplicate' >> beam.ParDo(DeduplicateRecords(key_fields))
        )

        # Write to BigQuery
        (
            deduped
            | 'Write to BigQuery' >> WriteToBigQuery(
                table=full_table,
                schema=get_bigquery_schema_for_batch(options.data_type),
                create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
                write_disposition=write_disposition,
                additional_bq_parameters={
                    'timePartitioning': {
                        'type': 'DAY',
                        'field': options.partition_field
                    }
                }
            )
        )

        # Write invalid records to separate table
        (
            validated.invalid
            | 'Write Invalid Records' >> WriteToBigQuery(
                table=f'{options.bq_dataset}.invalid_{options.data_type}',
                schema={
                    'fields': [
                        {'name': 'record', 'type': 'STRING', 'mode': 'NULLABLE'},
                        {'name': '_validation_errors', 'type': 'STRING', 'mode': 'NULLABLE'},
                        {'name': '_ingestion_timestamp', 'type': 'TIMESTAMP', 'mode': 'REQUIRED'},
                    ]
                },
                create_disposition=BigQueryDisposition.CREATE_IF_NEEDED,
                write_disposition=BigQueryDisposition.WRITE_APPEND
            )
        )

        logger.info(f"Batch pipeline completed for {options.data_type}")


if __name__ == '__main__':
    run_batch_pipeline()
