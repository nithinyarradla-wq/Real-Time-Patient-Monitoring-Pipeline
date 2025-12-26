"""
ML Model Training Pipeline for Clinical Risk Scoring
Trains and deploys risk prediction models using Vertex AI

Models:
- Sepsis Risk Prediction
- ICU Transfer Risk
- Patient Deterioration Score
"""

import logging
import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    classification_report, confusion_matrix
)
import xgboost as xgb
import joblib

from google.cloud import bigquery
from google.cloud import storage
from google.cloud import aiplatform
from google.cloud.aiplatform import Model, Endpoint

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for a risk prediction model."""
    name: str
    target_column: str
    feature_columns: List[str]
    model_type: str
    hyperparameters: Dict[str, Any]
    threshold: float
    description: str


@dataclass
class TrainingResult:
    """Results from model training."""
    model_name: str
    metrics: Dict[str, float]
    feature_importance: Dict[str, float]
    training_timestamp: str
    model_path: str
    version: str


class ClinicalRiskModelTrainer:
    """
    Trains clinical risk prediction models using XGBoost.
    Integrates with Vertex AI for model registry and deployment.
    """

    # Feature columns for risk models
    VITALS_FEATURES = [
        'hr_mean_1h', 'hr_mean_6h', 'hr_mean_24h', 'hr_max_24h', 'hr_min_24h',
        'hr_std_24h', 'hr_trend_24h', 'hr_cv_24h',
        'sbp_mean_1h', 'sbp_mean_6h', 'sbp_mean_24h', 'sbp_min_24h', 'sbp_trend_24h',
        'dbp_mean_24h', 'map_mean_24h', 'map_min_24h',
        'rr_mean_24h', 'rr_max_24h', 'spo2_mean_24h', 'spo2_min_24h',
        'temp_mean_24h', 'temp_max_24h',
        'shock_index_mean_6h', 'shock_index_max_24h',
        'vitals_count_24h', 'total_abnormal_24h', 'has_critical_vitals', 'sirs_criteria_count'
    ]

    LAB_FEATURES = [
        'lactate_latest', 'lactate_max_24h', 'creatinine_latest', 'creatinine_max_24h',
        'bilirubin_latest', 'wbc_latest', 'wbc_max_24h',
        'platelets_latest', 'platelets_min_24h', 'hemoglobin_latest',
        'potassium_latest', 'sodium_latest', 'glucose_latest',
        'procalcitonin_latest', 'unique_tests_24h', 'abnormal_labs_24h', 'critical_labs_24h',
        'renal_dysfunction', 'hepatic_dysfunction', 'coagulation_dysfunction',
        'sepsis_lab_indicator', 'aki_indicator'
    ]

    PATIENT_FEATURES = [
        'age_years', 'is_male', 'is_high_acuity', 'acuity_level', 'hours_since_admission',
        'total_encounters', 'inpatient_count', 'ed_count', 'icu_admission_count',
        'encounters_30d', 'encounters_90d', 'recent_icu_stay_90d',
        'has_diabetes', 'has_hypertension', 'has_heart_failure',
        'has_copd_asthma', 'has_ckd', 'has_cancer', 'comorbidity_count'
    ]

    MODEL_CONFIGS = {
        'sepsis_risk': ModelConfig(
            name='sepsis_risk',
            target_column='sepsis_onset_24h',
            feature_columns=VITALS_FEATURES + LAB_FEATURES + PATIENT_FEATURES,
            model_type='xgboost',
            hyperparameters={
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'min_child_weight': 3,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'scale_pos_weight': 5,  # Handle class imbalance
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'use_label_encoder': False
            },
            threshold=0.5,
            description='Predicts sepsis onset within 24 hours'
        ),
        'icu_transfer': ModelConfig(
            name='icu_transfer',
            target_column='icu_transfer_24h',
            feature_columns=VITALS_FEATURES + LAB_FEATURES + PATIENT_FEATURES,
            model_type='xgboost',
            hyperparameters={
                'max_depth': 5,
                'learning_rate': 0.05,
                'n_estimators': 300,
                'min_child_weight': 5,
                'subsample': 0.7,
                'colsample_bytree': 0.7,
                'reg_alpha': 0.5,
                'reg_lambda': 2.0,
                'scale_pos_weight': 8,
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'use_label_encoder': False
            },
            threshold=0.4,
            description='Predicts ICU transfer within 24 hours'
        ),
        'deterioration': ModelConfig(
            name='deterioration',
            target_column='rapid_response_24h',
            feature_columns=VITALS_FEATURES + LAB_FEATURES + PATIENT_FEATURES,
            model_type='xgboost',
            hyperparameters={
                'max_depth': 6,
                'learning_rate': 0.08,
                'n_estimators': 250,
                'min_child_weight': 4,
                'subsample': 0.75,
                'colsample_bytree': 0.75,
                'reg_alpha': 0.3,
                'reg_lambda': 1.5,
                'scale_pos_weight': 10,
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'use_label_encoder': False
            },
            threshold=0.35,
            description='Predicts patient deterioration requiring rapid response'
        )
    }

    def __init__(self, project_id: str, region: str, staging_bucket: str):
        self.project_id = project_id
        self.region = region
        self.staging_bucket = staging_bucket
        self.bq_client = bigquery.Client(project=project_id)
        self.storage_client = storage.Client(project=project_id)

        # Initialize Vertex AI
        aiplatform.init(project=project_id, location=region)

    def load_training_data(self, model_name: str, sample_size: Optional[int] = None) -> pd.DataFrame:
        """
        Load training data from BigQuery.

        Args:
            model_name: Name of the model to train
            sample_size: Optional limit on training samples

        Returns:
            DataFrame with features and target
        """
        config = self.MODEL_CONFIGS[model_name]

        # Build feature column list
        feature_cols = ', '.join(config.feature_columns)

        # Query for labeled training data
        query = f"""
        SELECT
            patient_id,
            encounter_id,
            {feature_cols},
            {config.target_column}
        FROM `{self.project_id}.feature_store.training_dataset`
        WHERE {config.target_column} IS NOT NULL
        """

        if sample_size:
            query += f" LIMIT {sample_size}"

        logger.info(f"Loading training data for {model_name}")
        df = self.bq_client.query(query).to_dataframe()

        logger.info(f"Loaded {len(df)} training samples")
        return df

    def preprocess_data(
        self,
        df: pd.DataFrame,
        config: ModelConfig,
        fit_scaler: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
        """
        Preprocess data for model training.

        Args:
            df: Input DataFrame
            config: Model configuration
            fit_scaler: Whether to fit a new scaler

        Returns:
            Tuple of (X, y, scaler)
        """
        # Extract features and target
        feature_cols = [c for c in config.feature_columns if c in df.columns]
        X = df[feature_cols].copy()
        y = df[config.target_column].values

        # Handle missing values
        X = X.fillna(X.median())

        # Handle infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())

        # Scale features
        scaler = StandardScaler()
        if fit_scaler:
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = scaler.transform(X)

        return X_scaled, y, scaler

    def train_model(
        self,
        model_name: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> xgb.XGBClassifier:
        """
        Train XGBoost model with early stopping.

        Args:
            model_name: Name of the model
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels

        Returns:
            Trained XGBoost model
        """
        config = self.MODEL_CONFIGS[model_name]

        logger.info(f"Training {model_name} model...")

        model = xgb.XGBClassifier(**config.hyperparameters)

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            early_stopping_rounds=20,
            verbose=True
        )

        logger.info(f"Training completed. Best iteration: {model.best_iteration}")
        return model

    def evaluate_model(
        self,
        model: xgb.XGBClassifier,
        X_test: np.ndarray,
        y_test: np.ndarray,
        config: ModelConfig,
        feature_names: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate model performance.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test labels
            config: Model configuration
            feature_names: List of feature names

        Returns:
            Dictionary of evaluation metrics
        """
        # Get predictions
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_pred_proba >= config.threshold).astype(int)

        # Calculate metrics
        metrics = {
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'average_precision': average_precision_score(y_test, y_pred_proba),
            'threshold': config.threshold
        }

        # Precision-Recall at different thresholds
        precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)

        # Find optimal threshold (maximize F1)
        f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        optimal_idx = np.argmax(f1_scores)
        metrics['optimal_threshold'] = float(thresholds[optimal_idx]) if optimal_idx < len(thresholds) else 0.5
        metrics['optimal_f1'] = float(f1_scores[optimal_idx])

        # Confusion matrix at specified threshold
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0
        metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0

        # Feature importance
        importance = model.feature_importances_
        feature_importance = dict(zip(feature_names, importance.tolist()))
        metrics['feature_importance'] = dict(
            sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:20]
        )

        logger.info(f"Model evaluation - AUC: {metrics['roc_auc']:.4f}, "
                   f"Sensitivity: {metrics['sensitivity']:.4f}, "
                   f"Specificity: {metrics['specificity']:.4f}")

        return metrics

    def cross_validate(
        self,
        model_name: str,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5
    ) -> Dict[str, List[float]]:
        """
        Perform stratified k-fold cross-validation.

        Args:
            model_name: Name of the model
            X: Features
            y: Labels
            n_folds: Number of folds

        Returns:
            Dictionary of metrics across folds
        """
        config = self.MODEL_CONFIGS[model_name]

        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)

        cv_metrics = {
            'auc': [],
            'sensitivity': [],
            'specificity': [],
            'ppv': []
        }

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            logger.info(f"Training fold {fold + 1}/{n_folds}")

            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = xgb.XGBClassifier(**config.hyperparameters)
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                     early_stopping_rounds=20, verbose=False)

            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = (y_pred_proba >= config.threshold).astype(int)

            cv_metrics['auc'].append(roc_auc_score(y_val, y_pred_proba))

            cm = confusion_matrix(y_val, y_pred)
            tn, fp, fn, tp = cm.ravel()
            cv_metrics['sensitivity'].append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            cv_metrics['specificity'].append(tn / (tn + fp) if (tn + fp) > 0 else 0)
            cv_metrics['ppv'].append(tp / (tp + fp) if (tp + fp) > 0 else 0)

        # Calculate mean and std
        cv_summary = {}
        for metric, values in cv_metrics.items():
            cv_summary[f'{metric}_mean'] = np.mean(values)
            cv_summary[f'{metric}_std'] = np.std(values)

        logger.info(f"CV Results - AUC: {cv_summary['auc_mean']:.4f} (+/- {cv_summary['auc_std']:.4f})")
        return cv_summary

    def save_model_artifacts(
        self,
        model: xgb.XGBClassifier,
        scaler: StandardScaler,
        config: ModelConfig,
        metrics: Dict[str, Any],
        feature_names: List[str]
    ) -> str:
        """
        Save model artifacts to Cloud Storage.

        Args:
            model: Trained model
            scaler: Fitted scaler
            config: Model configuration
            metrics: Evaluation metrics
            feature_names: List of feature names

        Returns:
            GCS path to model artifacts
        """
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        model_dir = f"models/{config.name}/{timestamp}"
        local_dir = f"/tmp/{model_dir}"
        os.makedirs(local_dir, exist_ok=True)

        # Save model
        model_path = os.path.join(local_dir, "model.joblib")
        joblib.dump(model, model_path)

        # Save scaler
        scaler_path = os.path.join(local_dir, "scaler.joblib")
        joblib.dump(scaler, scaler_path)

        # Save metadata
        metadata = {
            'model_name': config.name,
            'model_type': config.model_type,
            'description': config.description,
            'feature_names': feature_names,
            'threshold': config.threshold,
            'hyperparameters': config.hyperparameters,
            'metrics': metrics,
            'training_timestamp': timestamp,
            'version': timestamp
        }
        metadata_path = os.path.join(local_dir, "metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        # Upload to GCS
        bucket = self.storage_client.bucket(self.staging_bucket)

        for filename in ['model.joblib', 'scaler.joblib', 'metadata.json']:
            blob = bucket.blob(f"{model_dir}/{filename}")
            blob.upload_from_filename(os.path.join(local_dir, filename))

        gcs_path = f"gs://{self.staging_bucket}/{model_dir}"
        logger.info(f"Model artifacts saved to {gcs_path}")

        return gcs_path

    def register_model_vertex(
        self,
        model_name: str,
        gcs_path: str,
        metrics: Dict[str, Any]
    ) -> Model:
        """
        Register model in Vertex AI Model Registry.

        Args:
            model_name: Name of the model
            gcs_path: GCS path to model artifacts
            metrics: Model metrics

        Returns:
            Vertex AI Model object
        """
        logger.info(f"Registering model {model_name} in Vertex AI")

        # Upload model to Vertex AI
        model = aiplatform.Model.upload(
            display_name=f"clinical-{model_name}",
            artifact_uri=gcs_path,
            serving_container_image_uri="us-docker.pkg.dev/vertex-ai/prediction/sklearn-cpu.1-0:latest",
            labels={
                'model_type': 'risk_prediction',
                'clinical_domain': 'patient_safety'
            },
            description=f"Clinical risk model: {model_name}"
        )

        logger.info(f"Model registered: {model.resource_name}")
        return model

    def deploy_model_endpoint(
        self,
        model: Model,
        endpoint_name: str,
        min_replicas: int = 1,
        max_replicas: int = 3
    ) -> Endpoint:
        """
        Deploy model to Vertex AI endpoint.

        Args:
            model: Vertex AI Model
            endpoint_name: Name for the endpoint
            min_replicas: Minimum number of replicas
            max_replicas: Maximum number of replicas

        Returns:
            Vertex AI Endpoint object
        """
        logger.info(f"Deploying model to endpoint: {endpoint_name}")

        # Create or get existing endpoint
        endpoints = aiplatform.Endpoint.list(
            filter=f'display_name="{endpoint_name}"'
        )

        if endpoints:
            endpoint = endpoints[0]
        else:
            endpoint = aiplatform.Endpoint.create(
                display_name=endpoint_name,
                labels={'clinical_domain': 'patient_safety'}
            )

        # Deploy model
        model.deploy(
            endpoint=endpoint,
            deployed_model_display_name=f"{endpoint_name}-deployed",
            machine_type="n1-standard-4",
            min_replica_count=min_replicas,
            max_replica_count=max_replicas,
            traffic_percentage=100
        )

        logger.info(f"Model deployed to endpoint: {endpoint.resource_name}")
        return endpoint

    def run_training_pipeline(
        self,
        model_name: str,
        deploy: bool = False
    ) -> TrainingResult:
        """
        Run complete training pipeline for a model.

        Args:
            model_name: Name of the model to train
            deploy: Whether to deploy to endpoint

        Returns:
            TrainingResult with model details
        """
        config = self.MODEL_CONFIGS[model_name]
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        # Load data
        df = self.load_training_data(model_name)

        # Preprocess
        feature_cols = [c for c in config.feature_columns if c in df.columns]
        X, y, scaler = self.preprocess_data(df, config)

        # Split data
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=42
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
        )

        logger.info(f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

        # Train model
        model = self.train_model(model_name, X_train, y_train, X_val, y_val)

        # Evaluate
        metrics = self.evaluate_model(model, X_test, y_test, config, feature_cols)

        # Cross-validation
        cv_metrics = self.cross_validate(model_name, X, y)
        metrics['cv_metrics'] = cv_metrics

        # Save artifacts
        gcs_path = self.save_model_artifacts(model, scaler, config, metrics, feature_cols)

        # Register and deploy if requested
        if deploy:
            vertex_model = self.register_model_vertex(model_name, gcs_path, metrics)
            self.deploy_model_endpoint(
                vertex_model,
                f"clinical-{model_name}-endpoint"
            )

        return TrainingResult(
            model_name=model_name,
            metrics=metrics,
            feature_importance=metrics.get('feature_importance', {}),
            training_timestamp=timestamp,
            model_path=gcs_path,
            version=timestamp
        )


class BigQueryMLTrainer:
    """
    Alternative training using BigQuery ML for baseline models.
    Useful for quick experimentation and SQL-based modeling.
    """

    def __init__(self, project_id: str, dataset: str):
        self.project_id = project_id
        self.dataset = dataset
        self.client = bigquery.Client(project=project_id)

    def train_logistic_regression(self, model_name: str, target_column: str, feature_table: str):
        """
        Train a logistic regression model using BigQuery ML.
        """
        query = f"""
        CREATE OR REPLACE MODEL `{self.project_id}.{self.dataset}.bqml_{model_name}`
        OPTIONS(
            model_type='LOGISTIC_REG',
            input_label_cols=['{target_column}'],
            auto_class_weights=TRUE,
            l2_reg=0.1,
            max_iterations=50
        ) AS
        SELECT
            * EXCEPT(patient_id, encounter_id, feature_timestamp, feature_batch_id)
        FROM `{feature_table}`
        WHERE {target_column} IS NOT NULL
        """

        job = self.client.query(query)
        job.result()
        logger.info(f"BigQuery ML model trained: bqml_{model_name}")

    def train_boosted_tree(self, model_name: str, target_column: str, feature_table: str):
        """
        Train a boosted tree model using BigQuery ML.
        """
        query = f"""
        CREATE OR REPLACE MODEL `{self.project_id}.{self.dataset}.bqml_{model_name}_xgb`
        OPTIONS(
            model_type='BOOSTED_TREE_CLASSIFIER',
            input_label_cols=['{target_column}'],
            auto_class_weights=TRUE,
            num_parallel_tree=5,
            max_tree_depth=6,
            learn_rate=0.1,
            l2_reg=1.0,
            subsample=0.8,
            max_iterations=100
        ) AS
        SELECT
            * EXCEPT(patient_id, encounter_id, feature_timestamp, feature_batch_id)
        FROM `{feature_table}`
        WHERE {target_column} IS NOT NULL
        """

        job = self.client.query(query)
        job.result()
        logger.info(f"BigQuery ML boosted tree model trained: bqml_{model_name}_xgb")

    def evaluate_model(self, model_name: str):
        """
        Evaluate BigQuery ML model.
        """
        query = f"""
        SELECT *
        FROM ML.EVALUATE(MODEL `{self.project_id}.{self.dataset}.{model_name}`)
        """

        results = self.client.query(query).to_dataframe()
        return results.to_dict('records')[0]


def run_all_model_training(
    project_id: str,
    region: str,
    staging_bucket: str,
    deploy: bool = False
) -> Dict[str, TrainingResult]:
    """
    Train all clinical risk models.

    Args:
        project_id: GCP project ID
        region: GCP region
        staging_bucket: GCS bucket for artifacts
        deploy: Whether to deploy models

    Returns:
        Dictionary of training results
    """
    trainer = ClinicalRiskModelTrainer(project_id, region, staging_bucket)

    results = {}
    for model_name in ['sepsis_risk', 'icu_transfer', 'deterioration']:
        try:
            result = trainer.run_training_pipeline(model_name, deploy=deploy)
            results[model_name] = result
            logger.info(f"Successfully trained {model_name}")
        except Exception as e:
            logger.error(f"Failed to train {model_name}: {e}")

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train clinical risk models')
    parser.add_argument('--project_id', required=True, help='GCP project ID')
    parser.add_argument('--region', default='us-central1', help='GCP region')
    parser.add_argument('--staging_bucket', required=True, help='GCS bucket for artifacts')
    parser.add_argument('--model', choices=['sepsis_risk', 'icu_transfer', 'deterioration', 'all'],
                       default='all', help='Model to train')
    parser.add_argument('--deploy', action='store_true', help='Deploy to Vertex AI')

    args = parser.parse_args()

    if args.model == 'all':
        results = run_all_model_training(
            args.project_id, args.region, args.staging_bucket, args.deploy
        )
    else:
        trainer = ClinicalRiskModelTrainer(
            args.project_id, args.region, args.staging_bucket
        )
        result = trainer.run_training_pipeline(args.model, deploy=args.deploy)
        results = {args.model: result}

    for name, result in results.items():
        print(f"\n{name}:")
        print(f"  AUC: {result.metrics.get('roc_auc', 'N/A'):.4f}")
        print(f"  Model path: {result.model_path}")
