"""
Data Transformation and Staging Module
Transforms raw clinical data into normalized, analysis-ready formats

This module handles:
- Schema normalization across source systems
- Data type standardization
- Reference data enrichment
- Staging table population
"""

import logging
from datetime import datetime, date
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from google.cloud import bigquery

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataQualityLevel(Enum):
    """Data quality classification levels."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INVALID = "invalid"


@dataclass
class TransformationResult:
    """Result of a transformation operation."""
    success: bool
    record_count: int
    error_count: int
    quality_metrics: Dict[str, float]
    execution_time_seconds: float


class ClinicalDataTransformer:
    """
    Transforms raw clinical data into standardized staging format.
    Handles normalization, enrichment, and quality assessment.
    """

    def __init__(self, project_id: str, dataset_raw: str, dataset_staging: str):
        self.project_id = project_id
        self.dataset_raw = dataset_raw
        self.dataset_staging = dataset_staging
        self.client = bigquery.Client(project=project_id)

    def transform_vitals_to_staging(self, date_filter: Optional[str] = None) -> TransformationResult:
        """
        Transform raw vitals data to staging format.
        Normalizes units, calculates derived metrics, assigns quality scores.
        """

        date_clause = ""
        if date_filter:
            date_clause = f"AND DATE(_ingestion_timestamp) = '{date_filter}'"

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_staging}.stg_vitals` AS

        WITH raw_vitals AS (
            SELECT
                event_id,
                patient_id,
                encounter_id,
                TIMESTAMP(timestamp) AS measurement_timestamp,
                facility_id,
                unit_id,
                device_id,

                -- Normalize vitals with unit conversion
                heart_rate,
                bp_systolic,
                bp_diastolic,

                -- Temperature: convert to Fahrenheit if needed
                CASE
                    WHEN temperature > 50 THEN temperature  -- Already Fahrenheit
                    WHEN temperature BETWEEN 30 AND 45 THEN (temperature * 9/5) + 32  -- Celsius
                    ELSE temperature
                END AS temperature_f,

                respiratory_rate,
                spo2,
                pain_score,
                consciousness_level,
                source_system,
                _ingestion_timestamp

            FROM `{self.project_id}.{self.dataset_raw}.raw_vitals`
            WHERE patient_id IS NOT NULL
                AND timestamp IS NOT NULL
                {date_clause}
        ),

        enriched_vitals AS (
            SELECT
                v.*,

                -- Calculate MAP (Mean Arterial Pressure)
                CASE
                    WHEN bp_systolic IS NOT NULL AND bp_diastolic IS NOT NULL
                    THEN ROUND((bp_systolic + 2 * bp_diastolic) / 3, 1)
                    ELSE NULL
                END AS mean_arterial_pressure,

                -- Calculate Shock Index
                CASE
                    WHEN heart_rate IS NOT NULL AND bp_systolic IS NOT NULL AND bp_systolic > 0
                    THEN ROUND(heart_rate / bp_systolic, 3)
                    ELSE NULL
                END AS shock_index,

                -- Calculate Pulse Pressure
                CASE
                    WHEN bp_systolic IS NOT NULL AND bp_diastolic IS NOT NULL
                    THEN bp_systolic - bp_diastolic
                    ELSE NULL
                END AS pulse_pressure,

                -- Vital sign abnormality flags
                CASE WHEN heart_rate < 50 OR heart_rate > 120 THEN TRUE ELSE FALSE END AS hr_abnormal,
                CASE WHEN bp_systolic < 90 OR bp_systolic > 180 THEN TRUE ELSE FALSE END AS sbp_abnormal,
                CASE WHEN bp_diastolic < 50 OR bp_diastolic > 110 THEN TRUE ELSE FALSE END AS dbp_abnormal,
                CASE WHEN temperature_f < 96 OR temperature_f > 101 THEN TRUE ELSE FALSE END AS temp_abnormal,
                CASE WHEN respiratory_rate < 8 OR respiratory_rate > 25 THEN TRUE ELSE FALSE END AS rr_abnormal,
                CASE WHEN spo2 < 92 THEN TRUE ELSE FALSE END AS spo2_abnormal,

                -- Data completeness score (0-1)
                (
                    CAST(heart_rate IS NOT NULL AS INT64) +
                    CAST(bp_systolic IS NOT NULL AS INT64) +
                    CAST(bp_diastolic IS NOT NULL AS INT64) +
                    CAST(temperature_f IS NOT NULL AS INT64) +
                    CAST(respiratory_rate IS NOT NULL AS INT64) +
                    CAST(spo2 IS NOT NULL AS INT64)
                ) / 6.0 AS completeness_score

            FROM raw_vitals v
        ),

        quality_assessed AS (
            SELECT
                e.*,

                -- Count abnormal vitals
                (CAST(hr_abnormal AS INT64) + CAST(sbp_abnormal AS INT64) +
                 CAST(dbp_abnormal AS INT64) + CAST(temp_abnormal AS INT64) +
                 CAST(rr_abnormal AS INT64) + CAST(spo2_abnormal AS INT64)) AS abnormal_count,

                -- Quality tier
                CASE
                    WHEN completeness_score >= 0.8 THEN 'HIGH'
                    WHEN completeness_score >= 0.5 THEN 'MEDIUM'
                    WHEN completeness_score >= 0.2 THEN 'LOW'
                    ELSE 'INVALID'
                END AS data_quality_tier,

                -- Processing metadata
                CURRENT_TIMESTAMP() AS _staging_timestamp,
                '{datetime.utcnow().strftime("%Y%m%d%H%M%S")}' AS _batch_id

            FROM enriched_vitals e
        )

        SELECT * FROM quality_assessed
        """

        return self._execute_transformation(query, "vitals")

    def transform_labs_to_staging(self, date_filter: Optional[str] = None) -> TransformationResult:
        """
        Transform raw lab results to staging format.
        Normalizes units, calculates delta from reference ranges.
        """

        date_clause = ""
        if date_filter:
            date_clause = f"AND DATE(_ingestion_timestamp) = '{date_filter}'"

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_staging}.stg_labs` AS

        WITH raw_labs AS (
            SELECT
                event_id,
                patient_id,
                encounter_id,
                order_id,
                specimen_id,
                test_code,
                test_name,
                result_value,
                result_text,
                unit,
                reference_range_low,
                reference_range_high,
                abnormal_flag,
                critical_flag,
                TIMESTAMP(collection_timestamp) AS collection_timestamp,
                TIMESTAMP(result_timestamp) AS result_timestamp,
                status,
                source_system,
                _ingestion_timestamp

            FROM `{self.project_id}.{self.dataset_raw}.raw_labs`
            WHERE patient_id IS NOT NULL
                AND test_code IS NOT NULL
                {date_clause}
        ),

        enriched_labs AS (
            SELECT
                l.*,

                -- Calculate Z-score from reference range
                CASE
                    WHEN result_value IS NOT NULL
                        AND reference_range_low IS NOT NULL
                        AND reference_range_high IS NOT NULL
                        AND (reference_range_high - reference_range_low) > 0
                    THEN ROUND(
                        (result_value - (reference_range_low + reference_range_high) / 2) /
                        ((reference_range_high - reference_range_low) / 2),
                        3
                    )
                    ELSE NULL
                END AS result_z_score,

                -- Determine result category
                CASE
                    WHEN abnormal_flag IN ('LL', 'HH') OR critical_flag = TRUE THEN 'CRITICAL'
                    WHEN abnormal_flag IN ('L', 'H') THEN 'ABNORMAL'
                    WHEN abnormal_flag = 'N' OR abnormal_flag IS NULL THEN 'NORMAL'
                    ELSE 'UNKNOWN'
                END AS result_category,

                -- Calculate turnaround time (collection to result)
                CASE
                    WHEN collection_timestamp IS NOT NULL AND result_timestamp IS NOT NULL
                    THEN TIMESTAMP_DIFF(result_timestamp, collection_timestamp, MINUTE)
                    ELSE NULL
                END AS turnaround_minutes,

                -- Lab panel grouping
                CASE
                    WHEN test_code IN ('2160-0', '2823-3', '17861-6', '2951-2', '2075-0', '6299-2', '2345-7')
                        THEN 'BMP'  -- Basic Metabolic Panel
                    WHEN test_code IN ('6690-2', '789-8', '718-7', '4544-3', '787-2', '785-6')
                        THEN 'CBC'  -- Complete Blood Count
                    WHEN test_code IN ('1742-6', '1920-8', '1975-2', '6768-6', '2324-2')
                        THEN 'LFT'  -- Liver Function Tests
                    WHEN test_code IN ('2532-0', '33762-6', '30341-2')
                        THEN 'SEPSIS'  -- Sepsis markers
                    WHEN test_code IN ('2339-0', '41995-2', '30522-7')
                        THEN 'CARDIAC'  -- Cardiac markers
                    ELSE 'OTHER'
                END AS lab_panel

            FROM raw_labs l
        ),

        quality_assessed AS (
            SELECT
                e.*,

                -- Data quality score
                CASE
                    WHEN result_value IS NOT NULL
                        AND reference_range_low IS NOT NULL
                        AND reference_range_high IS NOT NULL
                    THEN 'HIGH'
                    WHEN result_value IS NOT NULL OR result_text IS NOT NULL
                    THEN 'MEDIUM'
                    ELSE 'LOW'
                END AS data_quality_tier,

                -- Processing metadata
                CURRENT_TIMESTAMP() AS _staging_timestamp

            FROM enriched_labs e
        )

        SELECT * FROM quality_assessed
        """

        return self._execute_transformation(query, "labs")

    def transform_admissions_to_staging(self, date_filter: Optional[str] = None) -> TransformationResult:
        """
        Transform raw admission events to staging format.
        Creates unified encounter timeline with derived metrics.
        """

        date_clause = ""
        if date_filter:
            date_clause = f"AND DATE(_ingestion_timestamp) = '{date_filter}'"

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_staging}.stg_encounters` AS

        WITH admission_events AS (
            SELECT
                event_id,
                patient_id,
                encounter_id,
                event_type,
                TIMESTAMP(event_timestamp) AS event_timestamp,
                patient_class,
                admission_type,
                facility_id,
                unit_id,
                bed_id,
                attending_provider_id,
                primary_diagnosis_code,
                primary_diagnosis_description,
                chief_complaint,
                acuity_level,
                discharge_disposition,
                length_of_stay_hours,
                source_system,
                _ingestion_timestamp,
                ROW_NUMBER() OVER (
                    PARTITION BY encounter_id, event_type
                    ORDER BY _ingestion_timestamp DESC
                ) AS row_num

            FROM `{self.project_id}.{self.dataset_raw}.raw_admissions`
            WHERE patient_id IS NOT NULL
                AND encounter_id IS NOT NULL
                {date_clause}
        ),

        deduped_events AS (
            SELECT * FROM admission_events WHERE row_num = 1
        ),

        encounter_timeline AS (
            SELECT
                encounter_id,
                patient_id,
                MIN(CASE WHEN event_type = 'ADMISSION' THEN event_timestamp END) AS admission_timestamp,
                MAX(CASE WHEN event_type = 'DISCHARGE' THEN event_timestamp END) AS discharge_timestamp,
                MAX(patient_class) AS patient_class,
                MAX(admission_type) AS admission_type,
                MAX(facility_id) AS facility_id,
                MAX(attending_provider_id) AS attending_provider_id,
                MAX(primary_diagnosis_code) AS primary_diagnosis_code,
                MAX(primary_diagnosis_description) AS primary_diagnosis_description,
                MAX(chief_complaint) AS chief_complaint,
                MAX(acuity_level) AS acuity_level,
                MAX(discharge_disposition) AS discharge_disposition,
                MAX(source_system) AS source_system,
                COUNT(CASE WHEN event_type = 'TRANSFER' THEN 1 END) AS transfer_count,
                ARRAY_AGG(DISTINCT unit_id IGNORE NULLS) AS units_visited

            FROM deduped_events
            GROUP BY encounter_id, patient_id
        ),

        enriched_encounters AS (
            SELECT
                e.*,

                -- Calculate length of stay
                CASE
                    WHEN admission_timestamp IS NOT NULL AND discharge_timestamp IS NOT NULL
                    THEN ROUND(TIMESTAMP_DIFF(discharge_timestamp, admission_timestamp, HOUR) / 24.0, 2)
                    ELSE NULL
                END AS length_of_stay_days,

                -- Encounter status
                CASE
                    WHEN discharge_timestamp IS NOT NULL THEN 'DISCHARGED'
                    WHEN admission_timestamp IS NOT NULL THEN 'ACTIVE'
                    ELSE 'UNKNOWN'
                END AS encounter_status,

                -- High acuity flag
                CASE
                    WHEN acuity_level <= 2 THEN TRUE
                    WHEN admission_type IN ('EMERGENCY', 'URGENT', 'TRAUMA') THEN TRUE
                    ELSE FALSE
                END AS is_high_acuity,

                -- ICU stay indicator (simplified logic)
                CASE
                    WHEN EXISTS (
                        SELECT 1 FROM UNNEST(units_visited) AS u
                        WHERE UPPER(u) LIKE '%ICU%' OR UPPER(u) LIKE '%CRITICAL%'
                    ) THEN TRUE
                    ELSE FALSE
                END AS had_icu_stay,

                -- Processing metadata
                CURRENT_TIMESTAMP() AS _staging_timestamp

            FROM encounter_timeline e
        )

        SELECT * FROM enriched_encounters
        """

        return self._execute_transformation(query, "encounters")

    def create_patient_master(self) -> TransformationResult:
        """
        Create master patient index combining demographics with encounter history.
        """

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_staging}.stg_patient_master` AS

        WITH demographics AS (
            SELECT
                patient_id,
                mrn,
                first_name,
                last_name,
                date_of_birth,
                gender,
                race,
                ethnicity,
                zip_code,
                is_deceased,
                death_date,
                primary_care_provider_id,
                ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY _ingestion_timestamp DESC) AS row_num
            FROM `{self.project_id}.{self.dataset_raw}.raw_demographics`
        ),

        latest_demographics AS (
            SELECT * FROM demographics WHERE row_num = 1
        ),

        encounter_summary AS (
            SELECT
                patient_id,
                COUNT(DISTINCT encounter_id) AS total_encounters,
                COUNT(DISTINCT CASE WHEN patient_class = 'INPATIENT' THEN encounter_id END) AS inpatient_count,
                COUNT(DISTINCT CASE WHEN patient_class = 'EMERGENCY' THEN encounter_id END) AS ed_count,
                MIN(admission_timestamp) AS first_encounter_date,
                MAX(admission_timestamp) AS last_encounter_date,
                SUM(CASE WHEN had_icu_stay THEN 1 ELSE 0 END) AS icu_admission_count,
                AVG(length_of_stay_days) AS avg_los_days

            FROM `{self.project_id}.{self.dataset_staging}.stg_encounters`
            GROUP BY patient_id
        ),

        diagnosis_history AS (
            SELECT
                patient_id,
                ARRAY_AGG(DISTINCT primary_diagnosis_code IGNORE NULLS LIMIT 20) AS diagnosis_codes,
                COUNT(DISTINCT primary_diagnosis_code) AS unique_diagnosis_count

            FROM `{self.project_id}.{self.dataset_staging}.stg_encounters`
            WHERE primary_diagnosis_code IS NOT NULL
            GROUP BY patient_id
        )

        SELECT
            d.patient_id,
            d.mrn,
            d.first_name,
            d.last_name,
            d.date_of_birth,

            -- Calculate age
            DATE_DIFF(CURRENT_DATE(), d.date_of_birth, YEAR) AS age_years,

            d.gender,
            d.race,
            d.ethnicity,
            d.zip_code,
            d.is_deceased,
            d.death_date,
            d.primary_care_provider_id,

            -- Encounter metrics
            COALESCE(e.total_encounters, 0) AS total_encounters,
            COALESCE(e.inpatient_count, 0) AS inpatient_count,
            COALESCE(e.ed_count, 0) AS ed_count,
            e.first_encounter_date,
            e.last_encounter_date,
            COALESCE(e.icu_admission_count, 0) AS icu_admission_count,
            e.avg_los_days,

            -- Diagnosis summary
            dh.diagnosis_codes,
            COALESCE(dh.unique_diagnosis_count, 0) AS unique_diagnosis_count,

            -- Risk indicators
            CASE
                WHEN e.ed_count >= 3 THEN TRUE
                WHEN e.icu_admission_count >= 2 THEN TRUE
                ELSE FALSE
            END AS is_high_utilizer,

            -- Processing metadata
            CURRENT_TIMESTAMP() AS _staging_timestamp

        FROM latest_demographics d
        LEFT JOIN encounter_summary e ON d.patient_id = e.patient_id
        LEFT JOIN diagnosis_history dh ON d.patient_id = dh.patient_id
        """

        return self._execute_transformation(query, "patient_master")

    def _execute_transformation(self, query: str, table_name: str) -> TransformationResult:
        """Execute a transformation query and return results."""
        start_time = datetime.utcnow()

        try:
            job = self.client.query(query)
            job.result()  # Wait for completion

            # Get row count
            count_query = f"""
            SELECT COUNT(*) as cnt
            FROM `{self.project_id}.{self.dataset_staging}.stg_{table_name}`
            """
            count_result = self.client.query(count_query).result()
            record_count = list(count_result)[0].cnt

            execution_time = (datetime.utcnow() - start_time).total_seconds()

            logger.info(f"Transformed {record_count} records to stg_{table_name}")

            return TransformationResult(
                success=True,
                record_count=record_count,
                error_count=0,
                quality_metrics={"completeness": 1.0},
                execution_time_seconds=execution_time
            )

        except Exception as e:
            logger.error(f"Transformation failed for {table_name}: {e}")
            execution_time = (datetime.utcnow() - start_time).total_seconds()

            return TransformationResult(
                success=False,
                record_count=0,
                error_count=1,
                quality_metrics={"completeness": 0.0},
                execution_time_seconds=execution_time
            )


class DimensionalModeler:
    """
    Creates dimensional model (star schema) from staging tables.
    Builds fact and dimension tables for analytics.
    """

    def __init__(self, project_id: str, dataset_staging: str, dataset_warehouse: str):
        self.project_id = project_id
        self.dataset_staging = dataset_staging
        self.dataset_warehouse = dataset_warehouse
        self.client = bigquery.Client(project=project_id)

    def build_dim_patient(self) -> TransformationResult:
        """Build patient dimension table."""

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_warehouse}.dim_patient` AS

        SELECT
            -- Surrogate key
            FARM_FINGERPRINT(patient_id) AS patient_sk,

            -- Natural key
            patient_id,
            mrn,

            -- Demographics
            first_name,
            last_name,
            date_of_birth,
            age_years,
            gender,
            race,
            ethnicity,
            zip_code,

            -- Status
            is_deceased,
            death_date,
            CASE WHEN is_deceased THEN 'Deceased' ELSE 'Active' END AS patient_status,

            -- Care relationships
            primary_care_provider_id,

            -- Utilization metrics
            total_encounters,
            inpatient_count,
            ed_count,
            icu_admission_count,
            is_high_utilizer,

            -- Audit
            _staging_timestamp AS effective_from,
            TIMESTAMP('9999-12-31') AS effective_to,
            TRUE AS is_current,
            CURRENT_TIMESTAMP() AS _created_at

        FROM `{self.project_id}.{self.dataset_staging}.stg_patient_master`
        """

        return self._execute_query(query, "dim_patient")

    def build_dim_date(self) -> TransformationResult:
        """Build date dimension table."""

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_warehouse}.dim_date` AS

        SELECT
            FORMAT_DATE('%Y%m%d', d) AS date_sk,
            d AS full_date,
            EXTRACT(YEAR FROM d) AS year,
            EXTRACT(QUARTER FROM d) AS quarter,
            EXTRACT(MONTH FROM d) AS month,
            FORMAT_DATE('%B', d) AS month_name,
            EXTRACT(WEEK FROM d) AS week_of_year,
            EXTRACT(DAY FROM d) AS day_of_month,
            EXTRACT(DAYOFWEEK FROM d) AS day_of_week,
            FORMAT_DATE('%A', d) AS day_name,
            CASE WHEN EXTRACT(DAYOFWEEK FROM d) IN (1, 7) THEN TRUE ELSE FALSE END AS is_weekend,

            -- Fiscal periods (assuming fiscal year starts July 1)
            CASE
                WHEN EXTRACT(MONTH FROM d) >= 7 THEN EXTRACT(YEAR FROM d) + 1
                ELSE EXTRACT(YEAR FROM d)
            END AS fiscal_year,

            CASE
                WHEN EXTRACT(MONTH FROM d) >= 7 THEN EXTRACT(MONTH FROM d) - 6
                ELSE EXTRACT(MONTH FROM d) + 6
            END AS fiscal_month

        FROM UNNEST(GENERATE_DATE_ARRAY('2020-01-01', '2030-12-31')) AS d
        """

        return self._execute_query(query, "dim_date")

    def build_fact_vitals(self) -> TransformationResult:
        """Build vitals fact table."""

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_warehouse}.fact_vitals` AS

        SELECT
            -- Surrogate keys
            FARM_FINGERPRINT(CONCAT(event_id, CAST(measurement_timestamp AS STRING))) AS vitals_sk,
            FARM_FINGERPRINT(patient_id) AS patient_sk,
            FORMAT_TIMESTAMP('%Y%m%d', measurement_timestamp) AS date_sk,

            -- Natural keys
            event_id,
            patient_id,
            encounter_id,

            -- Time dimension
            measurement_timestamp,
            EXTRACT(HOUR FROM measurement_timestamp) AS measurement_hour,

            -- Location
            facility_id,
            unit_id,

            -- Measures
            heart_rate,
            bp_systolic,
            bp_diastolic,
            mean_arterial_pressure,
            pulse_pressure,
            temperature_f AS temperature,
            respiratory_rate,
            spo2,
            shock_index,
            pain_score,

            -- Flags
            hr_abnormal,
            sbp_abnormal,
            dbp_abnormal,
            temp_abnormal,
            rr_abnormal,
            spo2_abnormal,
            abnormal_count,

            -- Quality
            completeness_score,
            data_quality_tier,

            -- Audit
            source_system,
            _staging_timestamp,
            CURRENT_TIMESTAMP() AS _created_at

        FROM `{self.project_id}.{self.dataset_staging}.stg_vitals`
        WHERE data_quality_tier != 'INVALID'
        """

        return self._execute_query(query, "fact_vitals")

    def build_fact_labs(self) -> TransformationResult:
        """Build labs fact table."""

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_warehouse}.fact_labs` AS

        SELECT
            -- Surrogate keys
            FARM_FINGERPRINT(event_id) AS lab_sk,
            FARM_FINGERPRINT(patient_id) AS patient_sk,
            FORMAT_TIMESTAMP('%Y%m%d', result_timestamp) AS date_sk,

            -- Natural keys
            event_id,
            patient_id,
            encounter_id,
            order_id,
            specimen_id,

            -- Lab details
            test_code,
            test_name,
            lab_panel,

            -- Results
            result_value,
            result_text,
            unit,
            reference_range_low,
            reference_range_high,
            result_z_score,
            result_category,

            -- Flags
            abnormal_flag,
            critical_flag,

            -- Timing
            collection_timestamp,
            result_timestamp,
            turnaround_minutes,

            -- Quality
            data_quality_tier,
            status,

            -- Audit
            source_system,
            _staging_timestamp,
            CURRENT_TIMESTAMP() AS _created_at

        FROM `{self.project_id}.{self.dataset_staging}.stg_labs`
        """

        return self._execute_query(query, "fact_labs")

    def build_fact_encounters(self) -> TransformationResult:
        """Build encounters fact table."""

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset_warehouse}.fact_encounters` AS

        SELECT
            -- Surrogate keys
            FARM_FINGERPRINT(encounter_id) AS encounter_sk,
            FARM_FINGERPRINT(patient_id) AS patient_sk,
            FORMAT_TIMESTAMP('%Y%m%d', admission_timestamp) AS admission_date_sk,
            FORMAT_TIMESTAMP('%Y%m%d', discharge_timestamp) AS discharge_date_sk,

            -- Natural keys
            encounter_id,
            patient_id,

            -- Encounter details
            patient_class,
            admission_type,
            facility_id,
            attending_provider_id,
            primary_diagnosis_code,
            primary_diagnosis_description,
            chief_complaint,
            acuity_level,

            -- Outcome
            encounter_status,
            discharge_disposition,

            -- Measures
            length_of_stay_days,
            transfer_count,

            -- Flags
            is_high_acuity,
            had_icu_stay,

            -- Timing
            admission_timestamp,
            discharge_timestamp,

            -- Audit
            source_system,
            _staging_timestamp,
            CURRENT_TIMESTAMP() AS _created_at

        FROM `{self.project_id}.{self.dataset_staging}.stg_encounters`
        """

        return self._execute_query(query, "fact_encounters")

    def _execute_query(self, query: str, table_name: str) -> TransformationResult:
        """Execute a query and return transformation result."""
        start_time = datetime.utcnow()

        try:
            job = self.client.query(query)
            job.result()

            execution_time = (datetime.utcnow() - start_time).total_seconds()
            logger.info(f"Built {table_name} successfully")

            return TransformationResult(
                success=True,
                record_count=0,  # Would need separate count query
                error_count=0,
                quality_metrics={},
                execution_time_seconds=execution_time
            )

        except Exception as e:
            logger.error(f"Failed to build {table_name}: {e}")
            return TransformationResult(
                success=False,
                record_count=0,
                error_count=1,
                quality_metrics={},
                execution_time_seconds=(datetime.utcnow() - start_time).total_seconds()
            )


def run_staging_transformations(
    project_id: str,
    date_filter: Optional[str] = None
) -> Dict[str, TransformationResult]:
    """
    Run all staging transformations.

    Args:
        project_id: GCP project ID
        date_filter: Optional date to filter data (YYYY-MM-DD)

    Returns:
        Dictionary of transformation results by table name
    """
    transformer = ClinicalDataTransformer(
        project_id=project_id,
        dataset_raw="clinical_raw",
        dataset_staging="clinical_staging"
    )

    results = {}

    # Run transformations
    results['vitals'] = transformer.transform_vitals_to_staging(date_filter)
    results['labs'] = transformer.transform_labs_to_staging(date_filter)
    results['encounters'] = transformer.transform_admissions_to_staging(date_filter)
    results['patient_master'] = transformer.create_patient_master()

    return results


def run_dimensional_modeling(project_id: str) -> Dict[str, TransformationResult]:
    """
    Run dimensional modeling to create star schema.

    Args:
        project_id: GCP project ID

    Returns:
        Dictionary of transformation results by table name
    """
    modeler = DimensionalModeler(
        project_id=project_id,
        dataset_staging="clinical_staging",
        dataset_warehouse="clinical_warehouse"
    )

    results = {}

    # Build dimensions
    results['dim_patient'] = modeler.build_dim_patient()
    results['dim_date'] = modeler.build_dim_date()

    # Build facts
    results['fact_vitals'] = modeler.build_fact_vitals()
    results['fact_labs'] = modeler.build_fact_labs()
    results['fact_encounters'] = modeler.build_fact_encounters()

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run clinical data transformations')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--date_filter', help='Date filter (YYYY-MM-DD)')
    parser.add_argument('--skip_dimensional', action='store_true',
                       help='Skip dimensional modeling')

    args = parser.parse_args()

    # Run staging transformations
    staging_results = run_staging_transformations(args.project_id, args.date_filter)

    for table, result in staging_results.items():
        status = "SUCCESS" if result.success else "FAILED"
        print(f"{table}: {status} ({result.record_count} records)")

    # Run dimensional modeling
    if not args.skip_dimensional:
        dim_results = run_dimensional_modeling(args.project_id)

        for table, result in dim_results.items():
            status = "SUCCESS" if result.success else "FAILED"
            print(f"{table}: {status}")
