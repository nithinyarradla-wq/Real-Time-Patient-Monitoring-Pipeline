"""
Feature Engineering Pipeline for Clinical Risk Scoring
Computes rolling aggregates, trend features, and clinical risk indicators

Features are designed for:
- Sepsis prediction
- ICU transfer risk
- Patient deterioration scoring
"""

import logging
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

from google.cloud import bigquery
from google.cloud import aiplatform
from google.cloud.aiplatform import Featurestore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FeatureSpec:
    """Specification for a computed feature."""
    name: str
    description: str
    data_type: str
    aggregation: str
    window_hours: int
    source_table: str
    source_column: str


class VitalsFeatureEngineer:
    """
    Computes vitals-based features for risk prediction models.
    Includes rolling aggregates, trends, and variability metrics.
    """

    FEATURE_SPECS = [
        # Heart Rate Features
        FeatureSpec("hr_mean_1h", "Mean heart rate over 1 hour", "FLOAT", "AVG", 1, "fact_vitals", "heart_rate"),
        FeatureSpec("hr_mean_6h", "Mean heart rate over 6 hours", "FLOAT", "AVG", 6, "fact_vitals", "heart_rate"),
        FeatureSpec("hr_mean_24h", "Mean heart rate over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "heart_rate"),
        FeatureSpec("hr_max_24h", "Max heart rate over 24 hours", "FLOAT", "MAX", 24, "fact_vitals", "heart_rate"),
        FeatureSpec("hr_min_24h", "Min heart rate over 24 hours", "FLOAT", "MIN", 24, "fact_vitals", "heart_rate"),
        FeatureSpec("hr_std_24h", "Heart rate std dev over 24 hours", "FLOAT", "STDDEV", 24, "fact_vitals", "heart_rate"),

        # Blood Pressure Features
        FeatureSpec("sbp_mean_1h", "Mean systolic BP over 1 hour", "FLOAT", "AVG", 1, "fact_vitals", "bp_systolic"),
        FeatureSpec("sbp_mean_6h", "Mean systolic BP over 6 hours", "FLOAT", "AVG", 6, "fact_vitals", "bp_systolic"),
        FeatureSpec("sbp_mean_24h", "Mean systolic BP over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "bp_systolic"),
        FeatureSpec("sbp_min_24h", "Min systolic BP over 24 hours", "FLOAT", "MIN", 24, "fact_vitals", "bp_systolic"),
        FeatureSpec("dbp_mean_24h", "Mean diastolic BP over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "bp_diastolic"),
        FeatureSpec("map_mean_24h", "Mean MAP over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "mean_arterial_pressure"),
        FeatureSpec("map_min_24h", "Min MAP over 24 hours", "FLOAT", "MIN", 24, "fact_vitals", "mean_arterial_pressure"),

        # Respiratory Features
        FeatureSpec("rr_mean_24h", "Mean respiratory rate over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "respiratory_rate"),
        FeatureSpec("rr_max_24h", "Max respiratory rate over 24 hours", "FLOAT", "MAX", 24, "fact_vitals", "respiratory_rate"),
        FeatureSpec("spo2_mean_24h", "Mean SpO2 over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "spo2"),
        FeatureSpec("spo2_min_24h", "Min SpO2 over 24 hours", "FLOAT", "MIN", 24, "fact_vitals", "spo2"),

        # Temperature Features
        FeatureSpec("temp_mean_24h", "Mean temperature over 24 hours", "FLOAT", "AVG", 24, "fact_vitals", "temperature"),
        FeatureSpec("temp_max_24h", "Max temperature over 24 hours", "FLOAT", "MAX", 24, "fact_vitals", "temperature"),

        # Shock Index Features
        FeatureSpec("shock_index_mean_6h", "Mean shock index over 6 hours", "FLOAT", "AVG", 6, "fact_vitals", "shock_index"),
        FeatureSpec("shock_index_max_24h", "Max shock index over 24 hours", "FLOAT", "MAX", 24, "fact_vitals", "shock_index"),
    ]

    def __init__(self, project_id: str, dataset: str):
        self.project_id = project_id
        self.dataset = dataset
        self.client = bigquery.Client(project=project_id)

    def compute_rolling_features(self, reference_time: Optional[datetime] = None) -> str:
        """
        Compute rolling aggregate features for all active patients.

        Returns the BigQuery table containing computed features.
        """
        if reference_time is None:
            reference_time = datetime.utcnow()

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset}.vitals_features` AS

        WITH active_encounters AS (
            -- Get currently active inpatient encounters
            SELECT DISTINCT
                patient_id,
                encounter_id,
                admission_timestamp
            FROM `{self.project_id}.clinical_warehouse.fact_encounters`
            WHERE encounter_status = 'ACTIVE'
                AND patient_class = 'INPATIENT'
        ),

        vitals_windows AS (
            -- Join vitals with active encounters and compute time windows
            SELECT
                v.patient_id,
                v.encounter_id,
                v.measurement_timestamp,
                v.heart_rate,
                v.bp_systolic,
                v.bp_diastolic,
                v.mean_arterial_pressure,
                v.temperature,
                v.respiratory_rate,
                v.spo2,
                v.shock_index,
                v.abnormal_count,

                -- Time since admission
                TIMESTAMP_DIFF(v.measurement_timestamp, e.admission_timestamp, HOUR) AS hours_since_admission,

                -- Window membership flags
                CASE WHEN v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
                     THEN 1 ELSE 0 END AS in_1h_window,
                CASE WHEN v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 6 HOUR)
                     THEN 1 ELSE 0 END AS in_6h_window,
                CASE WHEN v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
                     THEN 1 ELSE 0 END AS in_24h_window

            FROM `{self.project_id}.clinical_warehouse.fact_vitals` v
            INNER JOIN active_encounters e
                ON v.patient_id = e.patient_id
                AND v.encounter_id = e.encounter_id
            WHERE v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
        ),

        aggregated_features AS (
            SELECT
                patient_id,
                encounter_id,

                -- 1-hour window aggregates
                AVG(CASE WHEN in_1h_window = 1 THEN heart_rate END) AS hr_mean_1h,
                AVG(CASE WHEN in_1h_window = 1 THEN bp_systolic END) AS sbp_mean_1h,

                -- 6-hour window aggregates
                AVG(CASE WHEN in_6h_window = 1 THEN heart_rate END) AS hr_mean_6h,
                AVG(CASE WHEN in_6h_window = 1 THEN bp_systolic END) AS sbp_mean_6h,
                AVG(CASE WHEN in_6h_window = 1 THEN shock_index END) AS shock_index_mean_6h,

                -- 24-hour window aggregates
                AVG(CASE WHEN in_24h_window = 1 THEN heart_rate END) AS hr_mean_24h,
                MAX(CASE WHEN in_24h_window = 1 THEN heart_rate END) AS hr_max_24h,
                MIN(CASE WHEN in_24h_window = 1 THEN heart_rate END) AS hr_min_24h,
                STDDEV(CASE WHEN in_24h_window = 1 THEN heart_rate END) AS hr_std_24h,

                AVG(CASE WHEN in_24h_window = 1 THEN bp_systolic END) AS sbp_mean_24h,
                MIN(CASE WHEN in_24h_window = 1 THEN bp_systolic END) AS sbp_min_24h,
                AVG(CASE WHEN in_24h_window = 1 THEN bp_diastolic END) AS dbp_mean_24h,
                AVG(CASE WHEN in_24h_window = 1 THEN mean_arterial_pressure END) AS map_mean_24h,
                MIN(CASE WHEN in_24h_window = 1 THEN mean_arterial_pressure END) AS map_min_24h,

                AVG(CASE WHEN in_24h_window = 1 THEN respiratory_rate END) AS rr_mean_24h,
                MAX(CASE WHEN in_24h_window = 1 THEN respiratory_rate END) AS rr_max_24h,

                AVG(CASE WHEN in_24h_window = 1 THEN spo2 END) AS spo2_mean_24h,
                MIN(CASE WHEN in_24h_window = 1 THEN spo2 END) AS spo2_min_24h,

                AVG(CASE WHEN in_24h_window = 1 THEN temperature END) AS temp_mean_24h,
                MAX(CASE WHEN in_24h_window = 1 THEN temperature END) AS temp_max_24h,

                MAX(CASE WHEN in_24h_window = 1 THEN shock_index END) AS shock_index_max_24h,

                -- Observation counts
                COUNT(CASE WHEN in_1h_window = 1 THEN 1 END) AS vitals_count_1h,
                COUNT(CASE WHEN in_6h_window = 1 THEN 1 END) AS vitals_count_6h,
                COUNT(CASE WHEN in_24h_window = 1 THEN 1 END) AS vitals_count_24h,

                -- Abnormal vital counts
                SUM(CASE WHEN in_24h_window = 1 THEN abnormal_count ELSE 0 END) AS total_abnormal_24h,

                -- Latest measurement time
                MAX(measurement_timestamp) AS last_vitals_timestamp,
                MAX(hours_since_admission) AS hours_since_admission

            FROM vitals_windows
            GROUP BY patient_id, encounter_id
        ),

        trend_features AS (
            -- Compute trend features (early vs late window comparison)
            SELECT
                a.*,

                -- Heart rate trend (comparing 6h mean to 24h mean)
                CASE
                    WHEN hr_mean_24h IS NOT NULL AND hr_mean_24h > 0
                    THEN (hr_mean_6h - hr_mean_24h) / hr_mean_24h
                    ELSE 0
                END AS hr_trend_24h,

                -- BP trend
                CASE
                    WHEN sbp_mean_24h IS NOT NULL AND sbp_mean_24h > 0
                    THEN (sbp_mean_6h - sbp_mean_24h) / sbp_mean_24h
                    ELSE 0
                END AS sbp_trend_24h,

                -- Heart rate variability indicator
                CASE
                    WHEN hr_std_24h IS NOT NULL AND hr_mean_24h IS NOT NULL AND hr_mean_24h > 0
                    THEN hr_std_24h / hr_mean_24h
                    ELSE 0
                END AS hr_cv_24h,  -- Coefficient of variation

                -- Minutes since last vitals
                TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), last_vitals_timestamp, MINUTE) AS minutes_since_last_vitals

            FROM aggregated_features a
        )

        SELECT
            t.*,

            -- Composite risk indicators
            CASE
                WHEN shock_index_max_24h > 1.0 THEN 1
                WHEN map_min_24h < 65 THEN 1
                WHEN hr_max_24h > 130 OR hr_min_24h < 40 THEN 1
                WHEN spo2_min_24h < 88 THEN 1
                ELSE 0
            END AS has_critical_vitals,

            -- SIRS criteria indicators (simplified)
            (CASE WHEN temp_max_24h > 100.4 OR temp_mean_24h < 96.8 THEN 1 ELSE 0 END +
             CASE WHEN hr_max_24h > 90 THEN 1 ELSE 0 END +
             CASE WHEN rr_max_24h > 20 THEN 1 ELSE 0 END
            ) AS sirs_criteria_count,

            -- Feature timestamp
            CURRENT_TIMESTAMP() AS feature_timestamp

        FROM trend_features t
        """

        job = self.client.query(query)
        job.result()

        logger.info("Computed vitals rolling features")
        return f"{self.project_id}.{self.dataset}.vitals_features"


class LabsFeatureEngineer:
    """
    Computes laboratory-based features for risk prediction.
    Focuses on sepsis, organ dysfunction, and deterioration markers.
    """

    # Critical lab tests for risk scoring
    CRITICAL_TESTS = {
        'lactate': ['2532-0'],
        'creatinine': ['2160-0'],
        'bilirubin': ['1975-2'],
        'wbc': ['6690-2'],
        'platelets': ['777-3'],
        'inr': ['5902-2'],
        'glucose': ['2345-7'],
        'potassium': ['2823-3'],
        'sodium': ['2951-2'],
        'bun': ['3094-0'],
        'hemoglobin': ['718-7'],
        'troponin': ['10839-9', '49563-0'],
        'procalcitonin': ['33762-6'],
    }

    def __init__(self, project_id: str, dataset: str):
        self.project_id = project_id
        self.dataset = dataset
        self.client = bigquery.Client(project=project_id)

    def compute_lab_features(self) -> str:
        """
        Compute laboratory-based features for active patients.

        Returns the BigQuery table containing computed features.
        """

        # Build CASE statements for each critical test
        test_cases = []
        for test_name, codes in self.CRITICAL_TESTS.items():
            codes_str = "', '".join(codes)
            test_cases.append(f"""
                MAX(CASE WHEN test_code IN ('{codes_str}') THEN result_value END) AS {test_name}_latest,
                MIN(CASE WHEN test_code IN ('{codes_str}') AND in_24h_window = 1 THEN result_value END) AS {test_name}_min_24h,
                MAX(CASE WHEN test_code IN ('{codes_str}') AND in_24h_window = 1 THEN result_value END) AS {test_name}_max_24h,
                SUM(CASE WHEN test_code IN ('{codes_str}') AND result_category = 'CRITICAL' AND in_24h_window = 1 THEN 1 ELSE 0 END) AS {test_name}_critical_count
            """)

        test_aggregations = ",\n".join(test_cases)

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset}.labs_features` AS

        WITH active_encounters AS (
            SELECT DISTINCT
                patient_id,
                encounter_id,
                admission_timestamp
            FROM `{self.project_id}.clinical_warehouse.fact_encounters`
            WHERE encounter_status = 'ACTIVE'
                AND patient_class = 'INPATIENT'
        ),

        labs_with_windows AS (
            SELECT
                l.patient_id,
                l.encounter_id,
                l.test_code,
                l.test_name,
                l.result_value,
                l.result_category,
                l.result_timestamp,
                l.abnormal_flag,
                l.lab_panel,

                -- Window membership
                CASE WHEN l.result_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
                     THEN 1 ELSE 0 END AS in_24h_window,
                CASE WHEN l.result_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 48 HOUR)
                     THEN 1 ELSE 0 END AS in_48h_window,

                -- Row number for latest result per test
                ROW_NUMBER() OVER (
                    PARTITION BY l.patient_id, l.encounter_id, l.test_code
                    ORDER BY l.result_timestamp DESC
                ) AS result_rank

            FROM `{self.project_id}.clinical_warehouse.fact_labs` l
            INNER JOIN active_encounters e
                ON l.patient_id = e.patient_id
                AND l.encounter_id = e.encounter_id
            WHERE l.result_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 48 HOUR)
                AND l.result_value IS NOT NULL
        ),

        lab_aggregates AS (
            SELECT
                patient_id,
                encounter_id,

                -- Critical test features
                {test_aggregations},

                -- Overall lab metrics
                COUNT(DISTINCT test_code) AS unique_tests_24h,
                SUM(CASE WHEN result_category = 'ABNORMAL' AND in_24h_window = 1 THEN 1 ELSE 0 END) AS abnormal_labs_24h,
                SUM(CASE WHEN result_category = 'CRITICAL' AND in_24h_window = 1 THEN 1 ELSE 0 END) AS critical_labs_24h,

                -- Panel-level metrics
                SUM(CASE WHEN lab_panel = 'SEPSIS' AND in_24h_window = 1 THEN 1 ELSE 0 END) AS sepsis_panel_count,
                SUM(CASE WHEN lab_panel = 'CARDIAC' AND in_24h_window = 1 THEN 1 ELSE 0 END) AS cardiac_panel_count,

                -- Latest lab timestamp
                MAX(result_timestamp) AS last_lab_timestamp

            FROM labs_with_windows
            GROUP BY patient_id, encounter_id
        )

        SELECT
            a.*,

            -- Organ dysfunction indicators (simplified SOFA-inspired)
            CASE WHEN creatinine_latest > 2.0 THEN 1 ELSE 0 END AS renal_dysfunction,
            CASE WHEN bilirubin_latest > 2.0 THEN 1 ELSE 0 END AS hepatic_dysfunction,
            CASE WHEN platelets_latest < 100 THEN 1 ELSE 0 END AS coagulation_dysfunction,

            -- Sepsis risk indicator
            CASE
                WHEN lactate_latest > 2.0 THEN 1
                WHEN wbc_latest > 12 OR wbc_latest < 4 THEN 1
                WHEN procalcitonin_latest > 0.5 THEN 1
                ELSE 0
            END AS sepsis_lab_indicator,

            -- Lactate trajectory
            CASE
                WHEN lactate_max_24h > lactate_min_24h * 1.5 THEN 'INCREASING'
                WHEN lactate_max_24h < lactate_min_24h * 0.75 THEN 'DECREASING'
                ELSE 'STABLE'
            END AS lactate_trajectory,

            -- AKI indicator (simplified)
            CASE
                WHEN creatinine_max_24h >= creatinine_min_24h * 1.5 THEN 1
                ELSE 0
            END AS aki_indicator,

            -- Minutes since last lab
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), last_lab_timestamp, MINUTE) AS minutes_since_last_lab,

            -- Feature timestamp
            CURRENT_TIMESTAMP() AS feature_timestamp

        FROM lab_aggregates a
        """

        job = self.client.query(query)
        job.result()

        logger.info("Computed labs features")
        return f"{self.project_id}.{self.dataset}.labs_features"


class PatientFeatureEngineer:
    """
    Computes patient-level features including demographics and history.
    """

    def __init__(self, project_id: str, dataset: str):
        self.project_id = project_id
        self.dataset = dataset
        self.client = bigquery.Client(project=project_id)

    def compute_patient_features(self) -> str:
        """
        Compute patient demographic and historical features.

        Returns the BigQuery table containing computed features.
        """

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset}.patient_features` AS

        WITH active_encounters AS (
            SELECT
                e.patient_id,
                e.encounter_id,
                e.admission_timestamp,
                e.patient_class,
                e.admission_type,
                e.is_high_acuity,
                e.acuity_level,
                e.primary_diagnosis_code,
                e.facility_id
            FROM `{self.project_id}.clinical_warehouse.fact_encounters` e
            WHERE e.encounter_status = 'ACTIVE'
                AND e.patient_class = 'INPATIENT'
        ),

        patient_demographics AS (
            SELECT
                p.patient_id,
                p.age_years,
                p.gender,
                p.race,
                p.is_deceased,

                -- Historical utilization
                p.total_encounters,
                p.inpatient_count,
                p.ed_count,
                p.icu_admission_count,
                p.is_high_utilizer,
                p.avg_los_days,
                p.unique_diagnosis_count

            FROM `{self.project_id}.clinical_warehouse.dim_patient` p
            WHERE p.is_current = TRUE
        ),

        comorbidity_features AS (
            -- Calculate comorbidity indicators from diagnosis history
            SELECT
                e.patient_id,
                e.encounter_id,

                -- Common comorbidity flags (simplified - would use full ICD-10 mapping in production)
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'E11%' THEN 1 ELSE 0 END) AS has_diabetes,
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'I10%' OR d.primary_diagnosis_code LIKE 'I11%' THEN 1 ELSE 0 END) AS has_hypertension,
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'I50%' THEN 1 ELSE 0 END) AS has_heart_failure,
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'J44%' OR d.primary_diagnosis_code LIKE 'J45%' THEN 1 ELSE 0 END) AS has_copd_asthma,
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'N18%' THEN 1 ELSE 0 END) AS has_ckd,
                MAX(CASE WHEN d.primary_diagnosis_code LIKE 'C%' OR d.primary_diagnosis_code LIKE 'D0%' THEN 1 ELSE 0 END) AS has_cancer,

                COUNT(DISTINCT d.primary_diagnosis_code) AS diagnosis_count_this_year

            FROM active_encounters e
            LEFT JOIN `{self.project_id}.clinical_warehouse.fact_encounters` d
                ON e.patient_id = d.patient_id
                AND d.admission_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 365 DAY)
            GROUP BY e.patient_id, e.encounter_id
        ),

        recent_encounters AS (
            -- Recent encounter patterns
            SELECT
                e.patient_id,
                e.encounter_id,

                -- 30-day lookback
                COUNT(DISTINCT CASE
                    WHEN prev.admission_timestamp >= TIMESTAMP_SUB(e.admission_timestamp, INTERVAL 30 DAY)
                         AND prev.encounter_id != e.encounter_id
                    THEN prev.encounter_id END
                ) AS encounters_30d,

                -- 90-day lookback
                COUNT(DISTINCT CASE
                    WHEN prev.admission_timestamp >= TIMESTAMP_SUB(e.admission_timestamp, INTERVAL 90 DAY)
                         AND prev.encounter_id != e.encounter_id
                    THEN prev.encounter_id END
                ) AS encounters_90d,

                -- Recent ICU stay
                MAX(CASE
                    WHEN prev.had_icu_stay = TRUE
                         AND prev.admission_timestamp >= TIMESTAMP_SUB(e.admission_timestamp, INTERVAL 90 DAY)
                         AND prev.encounter_id != e.encounter_id
                    THEN 1 ELSE 0 END
                ) AS recent_icu_stay_90d

            FROM active_encounters e
            LEFT JOIN `{self.project_id}.clinical_warehouse.fact_encounters` prev
                ON e.patient_id = prev.patient_id
            GROUP BY e.patient_id, e.encounter_id
        )

        SELECT
            ae.patient_id,
            ae.encounter_id,

            -- Demographics
            pd.age_years,
            pd.gender,
            pd.race,

            -- Age groups
            CASE
                WHEN pd.age_years < 18 THEN 'PEDIATRIC'
                WHEN pd.age_years < 40 THEN 'YOUNG_ADULT'
                WHEN pd.age_years < 65 THEN 'MIDDLE_AGED'
                WHEN pd.age_years < 80 THEN 'ELDERLY'
                ELSE 'VERY_ELDERLY'
            END AS age_group,

            -- Gender encoding
            CASE WHEN pd.gender = 'M' THEN 1 ELSE 0 END AS is_male,

            -- Current encounter context
            ae.admission_type,
            ae.is_high_acuity,
            ae.acuity_level,
            ae.primary_diagnosis_code,
            ae.facility_id,

            -- Hours since admission
            TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), ae.admission_timestamp, HOUR) AS hours_since_admission,

            -- Historical utilization
            pd.total_encounters,
            pd.inpatient_count,
            pd.ed_count,
            pd.icu_admission_count,
            pd.is_high_utilizer,
            COALESCE(pd.avg_los_days, 0) AS avg_los_days,

            -- Recent encounter patterns
            COALESCE(re.encounters_30d, 0) AS encounters_30d,
            COALESCE(re.encounters_90d, 0) AS encounters_90d,
            COALESCE(re.recent_icu_stay_90d, 0) AS recent_icu_stay_90d,

            -- Comorbidities
            COALESCE(cf.has_diabetes, 0) AS has_diabetes,
            COALESCE(cf.has_hypertension, 0) AS has_hypertension,
            COALESCE(cf.has_heart_failure, 0) AS has_heart_failure,
            COALESCE(cf.has_copd_asthma, 0) AS has_copd_asthma,
            COALESCE(cf.has_ckd, 0) AS has_ckd,
            COALESCE(cf.has_cancer, 0) AS has_cancer,

            -- Comorbidity count
            (COALESCE(cf.has_diabetes, 0) + COALESCE(cf.has_hypertension, 0) +
             COALESCE(cf.has_heart_failure, 0) + COALESCE(cf.has_copd_asthma, 0) +
             COALESCE(cf.has_ckd, 0) + COALESCE(cf.has_cancer, 0)) AS comorbidity_count,

            COALESCE(cf.diagnosis_count_this_year, 0) AS diagnosis_count_this_year,

            -- Feature timestamp
            CURRENT_TIMESTAMP() AS feature_timestamp

        FROM active_encounters ae
        LEFT JOIN patient_demographics pd ON ae.patient_id = pd.patient_id
        LEFT JOIN comorbidity_features cf ON ae.patient_id = cf.patient_id AND ae.encounter_id = cf.encounter_id
        LEFT JOIN recent_encounters re ON ae.patient_id = re.patient_id AND ae.encounter_id = re.encounter_id
        """

        job = self.client.query(query)
        job.result()

        logger.info("Computed patient features")
        return f"{self.project_id}.{self.dataset}.patient_features"


class FeatureStore:
    """
    Manages the combined feature store for ML model training and serving.
    Integrates with Vertex AI Feature Store.
    """

    def __init__(self, project_id: str, region: str, dataset: str):
        self.project_id = project_id
        self.region = region
        self.dataset = dataset
        self.client = bigquery.Client(project=project_id)

    def create_combined_feature_table(self) -> str:
        """
        Combine all feature tables into a single ML-ready feature table.

        Returns the BigQuery table containing all features.
        """

        query = f"""
        CREATE OR REPLACE TABLE `{self.project_id}.{self.dataset}.ml_features` AS

        SELECT
            -- Entity keys
            p.patient_id,
            p.encounter_id,

            -- Patient features
            p.age_years,
            p.is_male,
            p.is_high_acuity,
            p.acuity_level,
            p.hours_since_admission,
            p.total_encounters,
            p.inpatient_count,
            p.ed_count,
            p.icu_admission_count,
            p.encounters_30d,
            p.encounters_90d,
            p.recent_icu_stay_90d,
            p.has_diabetes,
            p.has_hypertension,
            p.has_heart_failure,
            p.has_copd_asthma,
            p.has_ckd,
            p.has_cancer,
            p.comorbidity_count,

            -- Vitals features
            v.hr_mean_1h,
            v.hr_mean_6h,
            v.hr_mean_24h,
            v.hr_max_24h,
            v.hr_min_24h,
            v.hr_std_24h,
            v.hr_trend_24h,
            v.hr_cv_24h,
            v.sbp_mean_1h,
            v.sbp_mean_6h,
            v.sbp_mean_24h,
            v.sbp_min_24h,
            v.sbp_trend_24h,
            v.dbp_mean_24h,
            v.map_mean_24h,
            v.map_min_24h,
            v.rr_mean_24h,
            v.rr_max_24h,
            v.spo2_mean_24h,
            v.spo2_min_24h,
            v.temp_mean_24h,
            v.temp_max_24h,
            v.shock_index_mean_6h,
            v.shock_index_max_24h,
            v.vitals_count_1h,
            v.vitals_count_6h,
            v.vitals_count_24h,
            v.total_abnormal_24h,
            v.has_critical_vitals,
            v.sirs_criteria_count,
            v.minutes_since_last_vitals,

            -- Labs features
            l.lactate_latest,
            l.lactate_max_24h,
            l.creatinine_latest,
            l.creatinine_max_24h,
            l.bilirubin_latest,
            l.wbc_latest,
            l.wbc_max_24h,
            l.platelets_latest,
            l.platelets_min_24h,
            l.hemoglobin_latest,
            l.potassium_latest,
            l.sodium_latest,
            l.glucose_latest,
            l.troponin_latest,
            l.procalcitonin_latest,
            l.unique_tests_24h,
            l.abnormal_labs_24h,
            l.critical_labs_24h,
            l.renal_dysfunction,
            l.hepatic_dysfunction,
            l.coagulation_dysfunction,
            l.sepsis_lab_indicator,
            l.aki_indicator,
            l.minutes_since_last_lab,

            -- Composite risk scores
            CASE
                WHEN v.has_critical_vitals = 1 THEN 1
                WHEN l.critical_labs_24h > 0 THEN 1
                WHEN v.sirs_criteria_count >= 2 AND l.sepsis_lab_indicator = 1 THEN 1
                ELSE 0
            END AS high_risk_flag,

            -- Organ failure score (simplified)
            (COALESCE(l.renal_dysfunction, 0) +
             COALESCE(l.hepatic_dysfunction, 0) +
             COALESCE(l.coagulation_dysfunction, 0) +
             CASE WHEN v.map_min_24h < 65 THEN 1 ELSE 0 END +
             CASE WHEN v.spo2_min_24h < 90 THEN 1 ELSE 0 END
            ) AS organ_failure_score,

            -- Feature freshness
            LEAST(
                COALESCE(v.minutes_since_last_vitals, 9999),
                COALESCE(l.minutes_since_last_lab, 9999)
            ) AS minutes_since_last_observation,

            -- Metadata
            CURRENT_TIMESTAMP() AS feature_timestamp,
            '{datetime.utcnow().strftime("%Y%m%d%H%M%S")}' AS feature_batch_id

        FROM `{self.project_id}.{self.dataset}.patient_features` p
        LEFT JOIN `{self.project_id}.{self.dataset}.vitals_features` v
            ON p.patient_id = v.patient_id AND p.encounter_id = v.encounter_id
        LEFT JOIN `{self.project_id}.{self.dataset}.labs_features` l
            ON p.patient_id = l.patient_id AND p.encounter_id = l.encounter_id
        """

        job = self.client.query(query)
        job.result()

        logger.info("Created combined ML feature table")
        return f"{self.project_id}.{self.dataset}.ml_features"

    def export_to_vertex_feature_store(self, featurestore_id: str, entity_type_id: str):
        """
        Export features to Vertex AI Feature Store for online serving.
        """
        aiplatform.init(project=self.project_id, location=self.region)

        # This is a simplified example - production would include full feature ingestion
        logger.info(f"Exporting features to Vertex AI Feature Store: {featurestore_id}")

        # In production, you would:
        # 1. Create/update feature definitions
        # 2. Batch import features from BigQuery
        # 3. Set up online serving

        pass


def run_feature_engineering(project_id: str, dataset: str = "feature_store") -> Dict[str, str]:
    """
    Run the complete feature engineering pipeline.

    Args:
        project_id: GCP project ID
        dataset: BigQuery dataset for features

    Returns:
        Dictionary of feature table names
    """
    results = {}

    # Compute individual feature groups
    vitals_engineer = VitalsFeatureEngineer(project_id, dataset)
    results['vitals'] = vitals_engineer.compute_rolling_features()

    labs_engineer = LabsFeatureEngineer(project_id, dataset)
    results['labs'] = labs_engineer.compute_lab_features()

    patient_engineer = PatientFeatureEngineer(project_id, dataset)
    results['patient'] = patient_engineer.compute_patient_features()

    # Create combined feature table
    feature_store = FeatureStore(project_id, "us-central1", dataset)
    results['ml_features'] = feature_store.create_combined_feature_table()

    logger.info("Feature engineering pipeline completed")
    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run feature engineering pipeline')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--dataset', default='feature_store', help='BigQuery dataset')

    args = parser.parse_args()

    results = run_feature_engineering(args.project_id, args.dataset)

    for feature_type, table in results.items():
        print(f"{feature_type}: {table}")
