"""
Apache Airflow DAGs for Clinical Risk Scoring Pipeline
Orchestrates data ingestion, transformation, feature engineering, and model training

DAGs:
1. clinical_batch_ingestion - Daily batch data ingestion
2. clinical_feature_pipeline - Feature engineering (every 4 hours)
3. clinical_model_training - Weekly model retraining
4. clinical_data_quality - Hourly data quality checks
"""

from datetime import datetime, timedelta
from typing import Dict, Any

from airflow import DAG
from airflow.decorators import task, task_group
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.providers.google.cloud.operators.dataflow import (
    DataflowCreatePythonJobOperator,
    DataflowStartFlexTemplateOperator
)
from airflow.providers.google.cloud.operators.bigquery import (
    BigQueryInsertJobOperator,
    BigQueryCheckOperator,
    BigQueryValueCheckOperator
)
from airflow.providers.google.cloud.operators.pubsub import PubSubPublishMessageOperator
from airflow.providers.google.cloud.sensors.bigquery import BigQueryTableExistenceSensor
from airflow.providers.google.cloud.transfers.gcs_to_bigquery import GCSToBigQueryOperator
from airflow.utils.trigger_rule import TriggerRule
from airflow.models import Variable

# Configuration
PROJECT_ID = Variable.get("gcp_project_id", default_var="health-care-analytics")
REGION = Variable.get("gcp_region", default_var="us-central1")
STAGING_BUCKET = Variable.get("staging_bucket", default_var="health-care-staging")
RAW_BUCKET = Variable.get("raw_bucket", default_var="health-care-raw-data")

# Default DAG arguments
default_args = {
    'owner': 'data-engineering',
    'depends_on_past': False,
    'email': ['data-alerts@healthcare.org'],
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'execution_timeout': timedelta(hours=2),
}


# =============================================================================
# DAG 1: Batch Data Ingestion (Daily)
# =============================================================================

with DAG(
    dag_id='clinical_batch_ingestion',
    default_args=default_args,
    description='Daily batch ingestion of clinical data from source systems',
    schedule_interval='0 2 * * *',  # Daily at 2 AM
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['clinical', 'ingestion', 'batch']
) as batch_ingestion_dag:

    start = EmptyOperator(task_id='start')
    end = EmptyOperator(task_id='end', trigger_rule=TriggerRule.ALL_DONE)

    @task_group(group_id='ingest_data_sources')
    def ingest_all_sources():
        """Ingest data from all source systems in parallel."""

        # Demographics ingestion
        ingest_demographics = DataflowCreatePythonJobOperator(
            task_id='ingest_demographics',
            py_file=f'gs://{STAGING_BUCKET}/dataflow/batch_pipeline.py',
            job_name='ingest-demographics-{{ ds_nodash }}',
            options={
                'input_path': f'gs://{RAW_BUCKET}/demographics/{{{{ ds }}}}/*.parquet',
                'input_format': 'parquet',
                'data_type': 'demographics',
                'bq_dataset': 'clinical_raw',
                'project': PROJECT_ID,
                'region': REGION,
                'temp_location': f'gs://{STAGING_BUCKET}/dataflow/temp',
                'staging_location': f'gs://{STAGING_BUCKET}/dataflow/staging',
            },
            location=REGION,
            project_id=PROJECT_ID,
        )

        # Billing data ingestion
        ingest_billing = DataflowCreatePythonJobOperator(
            task_id='ingest_billing',
            py_file=f'gs://{STAGING_BUCKET}/dataflow/batch_pipeline.py',
            job_name='ingest-billing-{{ ds_nodash }}',
            options={
                'input_path': f'gs://{RAW_BUCKET}/billing/{{{{ ds }}}}/*.parquet',
                'input_format': 'parquet',
                'data_type': 'billing',
                'bq_dataset': 'clinical_raw',
                'project': PROJECT_ID,
                'region': REGION,
            },
            location=REGION,
            project_id=PROJECT_ID,
        )

        # Scheduling data ingestion
        ingest_scheduling = DataflowCreatePythonJobOperator(
            task_id='ingest_scheduling',
            py_file=f'gs://{STAGING_BUCKET}/dataflow/batch_pipeline.py',
            job_name='ingest-scheduling-{{ ds_nodash }}',
            options={
                'input_path': f'gs://{RAW_BUCKET}/scheduling/{{{{ ds }}}}/*.parquet',
                'input_format': 'parquet',
                'data_type': 'scheduling',
                'bq_dataset': 'clinical_raw',
                'project': PROJECT_ID,
                'region': REGION,
            },
            location=REGION,
            project_id=PROJECT_ID,
        )

        return [ingest_demographics, ingest_billing, ingest_scheduling]

    @task_group(group_id='validate_ingestion')
    def validate_ingestion():
        """Validate that data was ingested successfully."""

        check_demographics = BigQueryCheckOperator(
            task_id='check_demographics_count',
            sql=f"""
                SELECT COUNT(*) > 0
                FROM `{PROJECT_ID}.clinical_raw.raw_demographics`
                WHERE DATE(_ingestion_timestamp) = '{{{{ ds }}}}'
            """,
            use_legacy_sql=False,
        )

        check_billing = BigQueryCheckOperator(
            task_id='check_billing_count',
            sql=f"""
                SELECT COUNT(*) > 0
                FROM `{PROJECT_ID}.clinical_raw.raw_billing`
                WHERE DATE(_ingestion_timestamp) = '{{{{ ds }}}}'
            """,
            use_legacy_sql=False,
        )

        return [check_demographics, check_billing]

    # Staging transformations
    run_staging_transforms = BigQueryInsertJobOperator(
        task_id='run_staging_transforms',
        configuration={
            'query': {
                'query': f"""
                    CALL `{PROJECT_ID}.clinical_staging.run_all_transformations`('{{{{ ds }}}}');
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Build dimensional model
    build_warehouse = BigQueryInsertJobOperator(
        task_id='build_warehouse_tables',
        configuration={
            'query': {
                'query': f"""
                    CALL `{PROJECT_ID}.clinical_warehouse.refresh_dimensions`();
                    CALL `{PROJECT_ID}.clinical_warehouse.refresh_facts`('{{{{ ds }}}}');
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Notify completion
    notify_success = PubSubPublishMessageOperator(
        task_id='notify_success',
        project_id=PROJECT_ID,
        topic='pipeline-notifications',
        messages=[{
            'data': b'Batch ingestion completed successfully',
            'attributes': {
                'pipeline': 'clinical_batch_ingestion',
                'status': 'success',
                'date': '{{ ds }}'
            }
        }],
    )

    # DAG flow
    start >> ingest_all_sources() >> validate_ingestion() >> run_staging_transforms >> build_warehouse >> notify_success >> end


# =============================================================================
# DAG 2: Feature Engineering Pipeline (Every 4 hours)
# =============================================================================

with DAG(
    dag_id='clinical_feature_pipeline',
    default_args=default_args,
    description='Compute ML features for risk scoring models',
    schedule_interval='0 */4 * * *',  # Every 4 hours
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['clinical', 'features', 'ml']
) as feature_dag:

    start = EmptyOperator(task_id='start')
    end = EmptyOperator(task_id='end', trigger_rule=TriggerRule.ALL_DONE)

    # Check prerequisites
    check_vitals_freshness = BigQueryValueCheckOperator(
        task_id='check_vitals_freshness',
        sql=f"""
            SELECT TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(_staging_timestamp), MINUTE)
            FROM `{PROJECT_ID}.clinical_staging.stg_vitals`
        """,
        pass_value=60,  # Max 60 minutes old
        use_legacy_sql=False,
    )

    # Compute vitals features
    compute_vitals_features = BigQueryInsertJobOperator(
        task_id='compute_vitals_features',
        configuration={
            'query': {
                'query': f"""
                    -- Vitals rolling aggregate features
                    CREATE OR REPLACE TABLE `{PROJECT_ID}.feature_store.vitals_features` AS
                    WITH active_patients AS (
                        SELECT DISTINCT patient_id, encounter_id
                        FROM `{PROJECT_ID}.clinical_warehouse.fact_encounters`
                        WHERE encounter_status = 'ACTIVE'
                    )
                    SELECT
                        v.patient_id,
                        v.encounter_id,
                        AVG(CASE WHEN v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
                            THEN heart_rate END) AS hr_mean_1h,
                        AVG(CASE WHEN v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 6 HOUR)
                            THEN heart_rate END) AS hr_mean_6h,
                        AVG(heart_rate) AS hr_mean_24h,
                        MAX(heart_rate) AS hr_max_24h,
                        MIN(heart_rate) AS hr_min_24h,
                        STDDEV(heart_rate) AS hr_std_24h,
                        -- Add more features...
                        CURRENT_TIMESTAMP() AS feature_timestamp
                    FROM `{PROJECT_ID}.clinical_warehouse.fact_vitals` v
                    INNER JOIN active_patients a USING (patient_id, encounter_id)
                    WHERE v.measurement_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
                    GROUP BY patient_id, encounter_id
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Compute labs features
    compute_labs_features = BigQueryInsertJobOperator(
        task_id='compute_labs_features',
        configuration={
            'query': {
                'query': f"""
                    CREATE OR REPLACE TABLE `{PROJECT_ID}.feature_store.labs_features` AS
                    SELECT
                        patient_id,
                        encounter_id,
                        MAX(CASE WHEN test_code = '2532-0' THEN result_value END) AS lactate_latest,
                        MAX(CASE WHEN test_code = '2160-0' THEN result_value END) AS creatinine_latest,
                        MAX(CASE WHEN test_code = '6690-2' THEN result_value END) AS wbc_latest,
                        -- Add more features...
                        CURRENT_TIMESTAMP() AS feature_timestamp
                    FROM `{PROJECT_ID}.clinical_warehouse.fact_labs`
                    WHERE result_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 24 HOUR)
                    GROUP BY patient_id, encounter_id
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Compute patient features
    compute_patient_features = BigQueryInsertJobOperator(
        task_id='compute_patient_features',
        configuration={
            'query': {
                'query': f"""
                    CREATE OR REPLACE TABLE `{PROJECT_ID}.feature_store.patient_features` AS
                    SELECT
                        e.patient_id,
                        e.encounter_id,
                        p.age_years,
                        CASE WHEN p.gender = 'M' THEN 1 ELSE 0 END AS is_male,
                        e.is_high_acuity,
                        e.acuity_level,
                        p.comorbidity_count,
                        -- Add more features...
                        CURRENT_TIMESTAMP() AS feature_timestamp
                    FROM `{PROJECT_ID}.clinical_warehouse.fact_encounters` e
                    LEFT JOIN `{PROJECT_ID}.clinical_warehouse.dim_patient` p USING (patient_id)
                    WHERE e.encounter_status = 'ACTIVE'
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Combine all features
    combine_features = BigQueryInsertJobOperator(
        task_id='combine_ml_features',
        configuration={
            'query': {
                'query': f"""
                    CREATE OR REPLACE TABLE `{PROJECT_ID}.feature_store.ml_features` AS
                    SELECT
                        p.*,
                        v.* EXCEPT(patient_id, encounter_id, feature_timestamp),
                        l.* EXCEPT(patient_id, encounter_id, feature_timestamp),
                        CURRENT_TIMESTAMP() AS feature_timestamp
                    FROM `{PROJECT_ID}.feature_store.patient_features` p
                    LEFT JOIN `{PROJECT_ID}.feature_store.vitals_features` v
                        ON p.patient_id = v.patient_id AND p.encounter_id = v.encounter_id
                    LEFT JOIN `{PROJECT_ID}.feature_store.labs_features` l
                        ON p.patient_id = l.patient_id AND p.encounter_id = l.encounter_id
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Trigger batch scoring
    trigger_batch_scoring = BashOperator(
        task_id='trigger_batch_scoring',
        bash_command=f"""
            python /home/airflow/gcs/dags/scripts/batch_scorer.py \
                --project_id {PROJECT_ID} \
                --region {REGION}
        """
    )

    # DAG flow
    start >> check_vitals_freshness
    check_vitals_freshness >> [compute_vitals_features, compute_labs_features, compute_patient_features]
    [compute_vitals_features, compute_labs_features, compute_patient_features] >> combine_features
    combine_features >> trigger_batch_scoring >> end


# =============================================================================
# DAG 3: Model Training Pipeline (Weekly)
# =============================================================================

with DAG(
    dag_id='clinical_model_training',
    default_args={
        **default_args,
        'execution_timeout': timedelta(hours=6),
    },
    description='Weekly retraining of clinical risk models',
    schedule_interval='0 0 * * 0',  # Weekly on Sunday midnight
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['clinical', 'ml', 'training']
) as training_dag:

    start = EmptyOperator(task_id='start')
    end = EmptyOperator(task_id='end', trigger_rule=TriggerRule.ALL_DONE)

    # Prepare training dataset
    prepare_training_data = BigQueryInsertJobOperator(
        task_id='prepare_training_dataset',
        configuration={
            'query': {
                'query': f"""
                    CREATE OR REPLACE TABLE `{PROJECT_ID}.feature_store.training_dataset` AS

                    WITH labeled_encounters AS (
                        SELECT
                            patient_id,
                            encounter_id,
                            -- Sepsis label (simplified)
                            CASE WHEN primary_diagnosis_code LIKE 'A41%' THEN 1 ELSE 0 END AS sepsis_onset_24h,
                            -- ICU transfer label
                            CASE WHEN had_icu_stay = TRUE THEN 1 ELSE 0 END AS icu_transfer_24h,
                            -- Deterioration label (rapid response called)
                            0 AS rapid_response_24h  -- Would come from actual RRT data
                        FROM `{PROJECT_ID}.clinical_warehouse.fact_encounters`
                        WHERE discharge_timestamp IS NOT NULL
                            AND admission_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 180 DAY)
                    )

                    SELECT
                        f.*,
                        l.sepsis_onset_24h,
                        l.icu_transfer_24h,
                        l.rapid_response_24h
                    FROM `{PROJECT_ID}.feature_store.ml_features` f
                    INNER JOIN labeled_encounters l
                        ON f.patient_id = l.patient_id
                        AND f.encounter_id = l.encounter_id
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    @task_group(group_id='train_models')
    def train_all_models():
        """Train all risk models in parallel."""

        train_sepsis = BashOperator(
            task_id='train_sepsis_model',
            bash_command=f"""
                python /home/airflow/gcs/dags/scripts/model_training.py \
                    --project_id {PROJECT_ID} \
                    --region {REGION} \
                    --staging_bucket {STAGING_BUCKET} \
                    --model sepsis_risk
            """
        )

        train_icu = BashOperator(
            task_id='train_icu_model',
            bash_command=f"""
                python /home/airflow/gcs/dags/scripts/model_training.py \
                    --project_id {PROJECT_ID} \
                    --region {REGION} \
                    --staging_bucket {STAGING_BUCKET} \
                    --model icu_transfer
            """
        )

        train_deterioration = BashOperator(
            task_id='train_deterioration_model',
            bash_command=f"""
                python /home/airflow/gcs/dags/scripts/model_training.py \
                    --project_id {PROJECT_ID} \
                    --region {REGION} \
                    --staging_bucket {STAGING_BUCKET} \
                    --model deterioration
            """
        )

        return [train_sepsis, train_icu, train_deterioration]

    # Validate model performance
    @task
    def validate_model_performance(**context):
        """Check if new models meet performance thresholds."""
        from google.cloud import storage
        import json

        storage_client = storage.Client()
        bucket = storage_client.bucket(STAGING_BUCKET)

        # Get latest model metrics
        models = ['sepsis_risk', 'icu_transfer', 'deterioration']
        min_auc = 0.75

        for model in models:
            # Find latest model version
            blobs = list(bucket.list_blobs(prefix=f'models/{model}/'))
            if not blobs:
                raise ValueError(f"No model artifacts found for {model}")

            # Get metadata from latest version
            latest = sorted(blobs, key=lambda x: x.name, reverse=True)[0]
            metadata_blob = bucket.blob(latest.name.rsplit('/', 1)[0] + '/metadata.json')
            metadata = json.loads(metadata_blob.download_as_string())

            auc = metadata.get('metrics', {}).get('roc_auc', 0)
            if auc < min_auc:
                raise ValueError(f"{model} AUC {auc:.4f} below threshold {min_auc}")

        return True

    # Deploy models
    @task
    def deploy_approved_models(**context):
        """Deploy models that passed validation."""
        from google.cloud import aiplatform

        aiplatform.init(project=PROJECT_ID, location=REGION)

        models = ['sepsis_risk', 'icu_transfer', 'deterioration']

        for model_name in models:
            # Find the model in registry
            models_list = aiplatform.Model.list(
                filter=f'display_name="clinical-{model_name}"',
                order_by='create_time desc'
            )

            if models_list:
                model = models_list[0]

                # Get or create endpoint
                endpoint_name = f"clinical-{model_name}-endpoint"
                endpoints = aiplatform.Endpoint.list(
                    filter=f'display_name="{endpoint_name}"'
                )

                if endpoints:
                    endpoint = endpoints[0]
                    # Undeploy existing model
                    for deployed in endpoint.gca_resource.deployed_models:
                        endpoint.undeploy(deployed.id)
                else:
                    endpoint = aiplatform.Endpoint.create(display_name=endpoint_name)

                # Deploy new model
                model.deploy(
                    endpoint=endpoint,
                    machine_type="n1-standard-4",
                    min_replica_count=1,
                    max_replica_count=3,
                    traffic_percentage=100
                )

        return True

    # Notify completion
    notify_training_complete = PubSubPublishMessageOperator(
        task_id='notify_training_complete',
        project_id=PROJECT_ID,
        topic='pipeline-notifications',
        messages=[{
            'data': b'Model training completed successfully',
            'attributes': {
                'pipeline': 'clinical_model_training',
                'status': 'success',
            }
        }],
    )

    # DAG flow
    start >> prepare_training_data >> train_all_models()
    train_all_models() >> validate_model_performance() >> deploy_approved_models()
    deploy_approved_models() >> notify_training_complete >> end


# =============================================================================
# DAG 4: Data Quality Checks (Hourly)
# =============================================================================

with DAG(
    dag_id='clinical_data_quality',
    default_args=default_args,
    description='Hourly data quality monitoring',
    schedule_interval='0 * * * *',  # Hourly
    start_date=datetime(2024, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=['clinical', 'data-quality', 'monitoring']
) as quality_dag:

    start = EmptyOperator(task_id='start')
    end = EmptyOperator(task_id='end', trigger_rule=TriggerRule.ALL_DONE)

    # Check streaming pipeline latency
    check_streaming_latency = BigQueryValueCheckOperator(
        task_id='check_streaming_latency',
        sql=f"""
            SELECT TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(_ingestion_timestamp), MINUTE)
            FROM `{PROJECT_ID}.clinical_raw.raw_vitals`
            WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
        """,
        pass_value=15,  # Max 15 minutes latency
        tolerance=5,
        use_legacy_sql=False,
    )

    # Check data completeness
    check_vitals_completeness = BigQueryCheckOperator(
        task_id='check_vitals_completeness',
        sql=f"""
            SELECT
                (SUM(CASE WHEN heart_rate IS NOT NULL THEN 1 ELSE 0 END) / COUNT(*)) >= 0.8
            FROM `{PROJECT_ID}.clinical_raw.raw_vitals`
            WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
        """,
        use_legacy_sql=False,
    )

    # Check for anomalies in vitals
    check_vitals_anomalies = BigQueryCheckOperator(
        task_id='check_vitals_anomalies',
        sql=f"""
            SELECT
                -- Check for unrealistic heart rates
                SUM(CASE WHEN heart_rate < 20 OR heart_rate > 300 THEN 1 ELSE 0 END) < 100
            FROM `{PROJECT_ID}.clinical_raw.raw_vitals`
            WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
        """,
        use_legacy_sql=False,
    )

    # Check feature freshness
    check_feature_freshness = BigQueryValueCheckOperator(
        task_id='check_feature_freshness',
        sql=f"""
            SELECT TIMESTAMP_DIFF(CURRENT_TIMESTAMP(), MAX(feature_timestamp), MINUTE)
            FROM `{PROJECT_ID}.feature_store.ml_features`
        """,
        pass_value=240,  # Max 4 hours old
        use_legacy_sql=False,
    )

    # Log quality metrics
    log_quality_metrics = BigQueryInsertJobOperator(
        task_id='log_quality_metrics',
        configuration={
            'query': {
                'query': f"""
                    INSERT INTO `{PROJECT_ID}.monitoring.data_quality_metrics`
                    SELECT
                        CURRENT_TIMESTAMP() AS check_timestamp,
                        'vitals' AS data_source,
                        COUNT(*) AS record_count,
                        AVG(CASE WHEN heart_rate IS NOT NULL THEN 1.0 ELSE 0.0 END) AS hr_completeness,
                        AVG(CASE WHEN bp_systolic IS NOT NULL THEN 1.0 ELSE 0.0 END) AS sbp_completeness,
                        SUM(CASE WHEN heart_rate < 20 OR heart_rate > 300 THEN 1 ELSE 0 END) AS hr_anomaly_count
                    FROM `{PROJECT_ID}.clinical_raw.raw_vitals`
                    WHERE _ingestion_timestamp >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 1 HOUR)
                """,
                'useLegacySql': False,
            }
        },
        location=REGION,
    )

    # Alert on quality issues
    @task(trigger_rule=TriggerRule.ONE_FAILED)
    def alert_quality_issues(**context):
        """Send alert when quality checks fail."""
        from google.cloud import pubsub_v1

        publisher = pubsub_v1.PublisherClient()
        topic_path = publisher.topic_path(PROJECT_ID, 'data-quality-alerts')

        message = {
            'alert_type': 'DATA_QUALITY',
            'severity': 'HIGH',
            'message': 'Data quality check failed',
            'timestamp': datetime.utcnow().isoformat(),
            'dag_run': context['dag_run'].run_id
        }

        publisher.publish(
            topic_path,
            json.dumps(message).encode('utf-8')
        )

    # DAG flow
    start >> [check_streaming_latency, check_vitals_completeness, check_vitals_anomalies, check_feature_freshness]
    [check_streaming_latency, check_vitals_completeness, check_vitals_anomalies] >> log_quality_metrics
    [check_streaming_latency, check_vitals_completeness, check_vitals_anomalies, check_feature_freshness] >> alert_quality_issues()
    [log_quality_metrics, alert_quality_issues()] >> end
