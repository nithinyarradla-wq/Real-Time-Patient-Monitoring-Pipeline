"""
Data Quality Framework using Great Expectations
Defines expectations and validation for clinical data pipelines

This module provides:
- Expectation suites for each data type
- Validation runners for batch and streaming
- Quality metrics logging and alerting
"""

import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass

import great_expectations as gx
from great_expectations.core.expectation_configuration import ExpectationConfiguration
from great_expectations.core.batch import RuntimeBatchRequest
from great_expectations.checkpoint import SimpleCheckpoint

from google.cloud import bigquery

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of a data quality validation."""
    suite_name: str
    success: bool
    statistics: Dict[str, Any]
    failed_expectations: List[str]
    validation_time: str
    run_id: str


class ClinicalDataQualityManager:
    """
    Manages data quality expectations and validations for clinical data.
    Uses Great Expectations framework.
    """

    def __init__(self, project_id: str, gx_root_dir: str = "/tmp/great_expectations"):
        self.project_id = project_id
        self.gx_root_dir = gx_root_dir
        self.context = self._initialize_context()

    def _initialize_context(self) -> gx.DataContext:
        """Initialize Great Expectations context."""
        context = gx.get_context(project_root_dir=self.gx_root_dir)
        return context

    def create_vitals_expectations(self) -> str:
        """
        Create expectation suite for vitals data.

        Returns:
            Name of the created suite
        """
        suite_name = "vitals_quality_suite"

        suite = self.context.add_expectation_suite(
            expectation_suite_name=suite_name,
            overwrite_existing=True
        )

        # Required fields expectations
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_to_exist",
                kwargs={"column": "patient_id"}
            )
        )

        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_to_exist",
                kwargs={"column": "timestamp"}
            )
        )

        # Null checks for critical columns
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={"column": "patient_id"}
            )
        )

        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={"column": "timestamp"}
            )
        )

        # Heart rate range validation
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "heart_rate",
                    "min_value": 20,
                    "max_value": 300,
                    "mostly": 0.99  # Allow 1% outliers
                }
            )
        )

        # Systolic BP range
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "bp_systolic",
                    "min_value": 40,
                    "max_value": 300,
                    "mostly": 0.99
                }
            )
        )

        # Diastolic BP range
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "bp_diastolic",
                    "min_value": 20,
                    "max_value": 200,
                    "mostly": 0.99
                }
            )
        )

        # Temperature range (Fahrenheit)
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "temperature",
                    "min_value": 90.0,
                    "max_value": 110.0,
                    "mostly": 0.99
                }
            )
        )

        # SpO2 range
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "spo2",
                    "min_value": 0,
                    "max_value": 100,
                    "mostly": 1.0
                }
            )
        )

        # Respiratory rate range
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "respiratory_rate",
                    "min_value": 4,
                    "max_value": 60,
                    "mostly": 0.99
                }
            )
        )

        # Data completeness - expect at least 80% of records have heart rate
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={
                    "column": "heart_rate",
                    "mostly": 0.80
                }
            )
        )

        # BP systolic should be greater than diastolic
        # Custom expectation would be needed for this
        # For now, we'll add a column pair expectation in a custom validator

        # Patient ID format validation (alphanumeric)
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_match_regex",
                kwargs={
                    "column": "patient_id",
                    "regex": r"^[A-Za-z0-9\-]+$"
                }
            )
        )

        # Save suite
        self.context.save_expectation_suite(suite)

        logger.info(f"Created expectation suite: {suite_name}")
        return suite_name

    def create_labs_expectations(self) -> str:
        """
        Create expectation suite for lab results data.

        Returns:
            Name of the created suite
        """
        suite_name = "labs_quality_suite"

        suite = self.context.add_expectation_suite(
            expectation_suite_name=suite_name,
            overwrite_existing=True
        )

        # Required fields
        for column in ['patient_id', 'test_code', 'result_timestamp']:
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_to_exist",
                    kwargs={"column": column}
                )
            )
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_not_be_null",
                    kwargs={"column": column}
                )
            )

        # Test code format (LOINC codes)
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_match_regex",
                kwargs={
                    "column": "test_code",
                    "regex": r"^\d{1,5}-\d$",  # LOINC format
                    "mostly": 0.95
                }
            )
        )

        # Result value should be numeric when present
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_of_type",
                kwargs={
                    "column": "result_value",
                    "type_": "float"
                }
            )
        )

        # Abnormal flag values
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_in_set",
                kwargs={
                    "column": "abnormal_flag",
                    "value_set": ["L", "LL", "H", "HH", "N", None],
                    "mostly": 1.0
                }
            )
        )

        # Status values
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_in_set",
                kwargs={
                    "column": "status",
                    "value_set": ["PRELIMINARY", "FINAL", "CORRECTED", "CANCELLED"],
                    "mostly": 1.0
                }
            )
        )

        # Result value non-negative for most lab tests
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "result_value",
                    "min_value": 0,
                    "mostly": 0.95  # Some labs can be negative
                }
            )
        )

        # Reference ranges should be valid
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_pair_values_A_to_be_greater_than_B",
                kwargs={
                    "column_A": "reference_range_high",
                    "column_B": "reference_range_low",
                    "or_equal": False,
                    "mostly": 1.0
                }
            )
        )

        self.context.save_expectation_suite(suite)
        logger.info(f"Created expectation suite: {suite_name}")
        return suite_name

    def create_admissions_expectations(self) -> str:
        """
        Create expectation suite for admission events data.

        Returns:
            Name of the created suite
        """
        suite_name = "admissions_quality_suite"

        suite = self.context.add_expectation_suite(
            expectation_suite_name=suite_name,
            overwrite_existing=True
        )

        # Required fields
        for column in ['patient_id', 'encounter_id', 'event_type', 'event_timestamp']:
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_to_exist",
                    kwargs={"column": column}
                )
            )
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_not_be_null",
                    kwargs={"column": column}
                )
            )

        # Event type values
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_in_set",
                kwargs={
                    "column": "event_type",
                    "value_set": ["ADMISSION", "DISCHARGE", "TRANSFER", "REGISTRATION", "PRE_ADMISSION"]
                }
            )
        )

        # Patient class values
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_in_set",
                kwargs={
                    "column": "patient_class",
                    "value_set": ["INPATIENT", "OUTPATIENT", "EMERGENCY", "OBSERVATION", "RECURRING", None]
                }
            )
        )

        # Acuity level range
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "acuity_level",
                    "min_value": 1,
                    "max_value": 5
                }
            )
        )

        # Discharge disposition for discharge events
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_in_set",
                kwargs={
                    "column": "discharge_disposition",
                    "value_set": [
                        "HOME", "HOME_HEALTH", "SNF", "REHAB", "LTAC",
                        "HOSPICE", "AMA", "EXPIRED", "TRANSFER", None
                    ]
                }
            )
        )

        # Length of stay should be non-negative
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "length_of_stay_hours",
                    "min_value": 0,
                    "mostly": 1.0
                }
            )
        )

        # Encounter ID uniqueness within event type
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_compound_columns_to_be_unique",
                kwargs={
                    "column_list": ["encounter_id", "event_type", "event_timestamp"]
                }
            )
        )

        self.context.save_expectation_suite(suite)
        logger.info(f"Created expectation suite: {suite_name}")
        return suite_name

    def create_features_expectations(self) -> str:
        """
        Create expectation suite for ML feature table.

        Returns:
            Name of the created suite
        """
        suite_name = "features_quality_suite"

        suite = self.context.add_expectation_suite(
            expectation_suite_name=suite_name,
            overwrite_existing=True
        )

        # Key columns
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={"column": "patient_id"}
            )
        )

        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={"column": "encounter_id"}
            )
        )

        # Feature freshness
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_not_be_null",
                kwargs={"column": "feature_timestamp"}
            )
        )

        # Age should be reasonable
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "age_years",
                    "min_value": 0,
                    "max_value": 120
                }
            )
        )

        # Binary features should be 0 or 1
        binary_features = [
            'is_male', 'is_high_acuity', 'has_diabetes', 'has_hypertension',
            'has_heart_failure', 'has_copd_asthma', 'has_ckd', 'has_cancer',
            'has_critical_vitals', 'renal_dysfunction', 'hepatic_dysfunction',
            'coagulation_dysfunction', 'sepsis_lab_indicator', 'aki_indicator'
        ]

        for feature in binary_features:
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_be_in_set",
                    kwargs={
                        "column": feature,
                        "value_set": [0, 1, None]
                    }
                )
            )

        # Shock index should be positive
        suite.add_expectation(
            ExpectationConfiguration(
                expectation_type="expect_column_values_to_be_between",
                kwargs={
                    "column": "shock_index_max_24h",
                    "min_value": 0,
                    "max_value": 5,
                    "mostly": 0.99
                }
            )
        )

        # Comorbidity count should match sum of individual flags
        # This would require a custom expectation

        # Feature completeness - at least 70% of vitals features should be present
        vitals_features = [
            'hr_mean_24h', 'sbp_mean_24h', 'dbp_mean_24h',
            'temp_mean_24h', 'rr_mean_24h', 'spo2_mean_24h'
        ]

        for feature in vitals_features:
            suite.add_expectation(
                ExpectationConfiguration(
                    expectation_type="expect_column_values_to_not_be_null",
                    kwargs={
                        "column": feature,
                        "mostly": 0.70
                    }
                )
            )

        self.context.save_expectation_suite(suite)
        logger.info(f"Created expectation suite: {suite_name}")
        return suite_name


class BigQueryDataQualityValidator:
    """
    Validates BigQuery tables against Great Expectations suites.
    """

    def __init__(self, project_id: str, quality_manager: ClinicalDataQualityManager):
        self.project_id = project_id
        self.quality_manager = quality_manager
        self.bq_client = bigquery.Client(project=project_id)

    def validate_table(
        self,
        dataset: str,
        table: str,
        suite_name: str,
        date_filter: Optional[str] = None
    ) -> ValidationResult:
        """
        Validate a BigQuery table against an expectation suite.

        Args:
            dataset: BigQuery dataset
            table: BigQuery table
            suite_name: Name of expectation suite
            date_filter: Optional date filter for incremental validation

        Returns:
            ValidationResult with pass/fail status and details
        """
        run_id = f"{table}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

        # Build query
        query = f"SELECT * FROM `{self.project_id}.{dataset}.{table}`"
        if date_filter:
            query += f" WHERE DATE(_ingestion_timestamp) = '{date_filter}'"

        # Load data
        df = self.bq_client.query(query).to_dataframe()

        if len(df) == 0:
            return ValidationResult(
                suite_name=suite_name,
                success=False,
                statistics={"evaluated_expectations": 0, "successful_expectations": 0},
                failed_expectations=["No data to validate"],
                validation_time=datetime.utcnow().isoformat(),
                run_id=run_id
            )

        # Create batch request
        batch_request = RuntimeBatchRequest(
            datasource_name="pandas_datasource",
            data_connector_name="runtime_data_connector",
            data_asset_name=table,
            runtime_parameters={"batch_data": df},
            batch_identifiers={"default_identifier_name": run_id}
        )

        # Get validator
        try:
            validator = self.quality_manager.context.get_validator(
                batch_request=batch_request,
                expectation_suite_name=suite_name
            )

            # Run validation
            results = validator.validate()

            # Parse results
            statistics = results.statistics
            failed = [
                result.expectation_config.expectation_type
                for result in results.results
                if not result.success
            ]

            return ValidationResult(
                suite_name=suite_name,
                success=results.success,
                statistics={
                    "evaluated_expectations": statistics["evaluated_expectations"],
                    "successful_expectations": statistics["successful_expectations"],
                    "unsuccessful_expectations": statistics["unsuccessful_expectations"],
                    "success_percent": statistics["success_percent"]
                },
                failed_expectations=failed,
                validation_time=datetime.utcnow().isoformat(),
                run_id=run_id
            )

        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return ValidationResult(
                suite_name=suite_name,
                success=False,
                statistics={"error": str(e)},
                failed_expectations=[str(e)],
                validation_time=datetime.utcnow().isoformat(),
                run_id=run_id
            )

    def run_all_validations(self, date_filter: Optional[str] = None) -> Dict[str, ValidationResult]:
        """
        Run validations for all clinical data tables.

        Returns:
            Dictionary of validation results by table name
        """
        validations = [
            ("clinical_raw", "raw_vitals", "vitals_quality_suite"),
            ("clinical_raw", "raw_labs", "labs_quality_suite"),
            ("clinical_raw", "raw_admissions", "admissions_quality_suite"),
            ("feature_store", "ml_features", "features_quality_suite"),
        ]

        results = {}

        for dataset, table, suite in validations:
            logger.info(f"Validating {dataset}.{table}")
            result = self.validate_table(dataset, table, suite, date_filter)
            results[f"{dataset}.{table}"] = result

            status = "PASSED" if result.success else "FAILED"
            logger.info(f"{table}: {status} ({result.statistics.get('success_percent', 0):.1f}%)")

        return results

    def log_results_to_bigquery(self, results: Dict[str, ValidationResult]):
        """
        Log validation results to BigQuery for monitoring.
        """
        rows = []
        for table_name, result in results.items():
            rows.append({
                "table_name": table_name,
                "suite_name": result.suite_name,
                "success": result.success,
                "evaluated_expectations": result.statistics.get("evaluated_expectations", 0),
                "successful_expectations": result.statistics.get("successful_expectations", 0),
                "success_percent": result.statistics.get("success_percent", 0),
                "failed_expectations": result.failed_expectations,
                "validation_time": result.validation_time,
                "run_id": result.run_id
            })

        table_id = f"{self.project_id}.monitoring.data_quality_validations"

        errors = self.bq_client.insert_rows_json(table_id, rows)
        if errors:
            logger.error(f"Error logging results: {errors}")
        else:
            logger.info(f"Logged {len(rows)} validation results")


def setup_quality_framework(project_id: str) -> ClinicalDataQualityManager:
    """
    Initialize the data quality framework and create all expectation suites.

    Args:
        project_id: GCP project ID

    Returns:
        Configured ClinicalDataQualityManager
    """
    manager = ClinicalDataQualityManager(project_id)

    # Create all expectation suites
    manager.create_vitals_expectations()
    manager.create_labs_expectations()
    manager.create_admissions_expectations()
    manager.create_features_expectations()

    logger.info("Data quality framework initialized")
    return manager


def run_quality_checks(
    project_id: str,
    date_filter: Optional[str] = None
) -> Dict[str, ValidationResult]:
    """
    Run complete data quality validation.

    Args:
        project_id: GCP project ID
        date_filter: Optional date filter

    Returns:
        Dictionary of validation results
    """
    manager = setup_quality_framework(project_id)
    validator = BigQueryDataQualityValidator(project_id, manager)

    results = validator.run_all_validations(date_filter)
    validator.log_results_to_bigquery(results)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run data quality checks')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--date', help='Date filter (YYYY-MM-DD)')
    parser.add_argument('--setup_only', action='store_true', help='Only setup suites')

    args = parser.parse_args()

    if args.setup_only:
        setup_quality_framework(args.project_id)
    else:
        results = run_quality_checks(args.project_id, args.date)

        print("\n=== Data Quality Results ===")
        for table, result in results.items():
            status = "✓ PASSED" if result.success else "✗ FAILED"
            print(f"{table}: {status}")
            if not result.success:
                print(f"  Failed: {', '.join(result.failed_expectations[:5])}")
