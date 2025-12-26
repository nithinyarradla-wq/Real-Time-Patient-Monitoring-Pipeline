# Clinical Risk Scoring Pipeline - Terraform Infrastructure
# GCP Resource Provisioning for Health Care Analytics Platform

terraform {
  required_version = ">= 1.0.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 5.0"
    }
  }

  backend "gcs" {
    bucket = "health-care-terraform-state"
    prefix = "clinical-pipeline"
  }
}

# =============================================================================
# Provider Configuration
# =============================================================================

provider "google" {
  project = var.project_id
  region  = var.region
}

provider "google-beta" {
  project = var.project_id
  region  = var.region
}

# =============================================================================
# Local Variables
# =============================================================================

locals {
  env_prefix = var.environment == "prod" ? "" : "${var.environment}-"

  common_labels = {
    environment = var.environment
    project     = "clinical-risk-scoring"
    managed_by  = "terraform"
    team        = "data-engineering"
  }

  # Service accounts
  dataflow_sa     = "dataflow-worker@${var.project_id}.iam.gserviceaccount.com"
  composer_sa     = "composer-worker@${var.project_id}.iam.gserviceaccount.com"
  vertex_sa       = "vertex-ai@${var.project_id}.iam.gserviceaccount.com"
}

# =============================================================================
# Enable Required APIs
# =============================================================================

resource "google_project_service" "required_apis" {
  for_each = toset([
    "bigquery.googleapis.com",
    "bigquerystorage.googleapis.com",
    "pubsub.googleapis.com",
    "dataflow.googleapis.com",
    "composer.googleapis.com",
    "aiplatform.googleapis.com",
    "storage.googleapis.com",
    "monitoring.googleapis.com",
    "logging.googleapis.com",
    "dlp.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudscheduler.googleapis.com",
    "cloudfunctions.googleapis.com",
  ])

  project            = var.project_id
  service            = each.key
  disable_on_destroy = false
}

# =============================================================================
# Cloud Storage Buckets
# =============================================================================

resource "google_storage_bucket" "raw_data" {
  name     = "${local.env_prefix}health-care-raw-data"
  location = var.region

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type          = "SetStorageClass"
      storage_class = "NEARLINE"
    }
  }

  lifecycle_rule {
    condition {
      age = 365
    }
    action {
      type          = "SetStorageClass"
      storage_class = "COLDLINE"
    }
  }

  labels = local.common_labels
}

resource "google_storage_bucket" "staging" {
  name     = "${local.env_prefix}health-care-staging"
  location = var.region

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }

  labels = local.common_labels
}

resource "google_storage_bucket" "ml_artifacts" {
  name     = "${local.env_prefix}health-care-ml-artifacts"
  location = var.region

  storage_class               = "STANDARD"
  uniform_bucket_level_access = true

  versioning {
    enabled = true
  }

  labels = local.common_labels
}

# =============================================================================
# Pub/Sub Topics and Subscriptions
# =============================================================================

resource "google_pubsub_topic" "clinical_vitals" {
  name = "${local.env_prefix}clinical-vitals-events"

  message_retention_duration = "86400s"  # 24 hours

  labels = local.common_labels
}

resource "google_pubsub_topic" "clinical_labs" {
  name = "${local.env_prefix}clinical-lab-results"

  message_retention_duration = "86400s"

  labels = local.common_labels
}

resource "google_pubsub_topic" "patient_admissions" {
  name = "${local.env_prefix}patient-admissions"

  message_retention_duration = "86400s"

  labels = local.common_labels
}

resource "google_pubsub_topic" "risk_scores" {
  name = "${local.env_prefix}patient-risk-scores"

  message_retention_duration = "86400s"

  labels = local.common_labels
}

resource "google_pubsub_topic" "clinical_alerts" {
  name = "${local.env_prefix}clinical-alerts"

  message_retention_duration = "604800s"  # 7 days

  labels = local.common_labels
}

resource "google_pubsub_topic" "pipeline_notifications" {
  name = "${local.env_prefix}pipeline-notifications"

  labels = local.common_labels
}

# Subscriptions for Dataflow
resource "google_pubsub_subscription" "vitals_dataflow" {
  name  = "${local.env_prefix}clinical-vitals-events-dataflow"
  topic = google_pubsub_topic.clinical_vitals.name

  ack_deadline_seconds       = 60
  message_retention_duration = "604800s"
  retain_acked_messages      = true

  expiration_policy {
    ttl = ""  # Never expires
  }

  labels = local.common_labels
}

resource "google_pubsub_subscription" "labs_dataflow" {
  name  = "${local.env_prefix}clinical-labs-dataflow"
  topic = google_pubsub_topic.clinical_labs.name

  ack_deadline_seconds       = 60
  message_retention_duration = "604800s"
  retain_acked_messages      = true

  expiration_policy {
    ttl = ""
  }

  labels = local.common_labels
}

resource "google_pubsub_subscription" "admissions_dataflow" {
  name  = "${local.env_prefix}patient-admissions-dataflow"
  topic = google_pubsub_topic.patient_admissions.name

  ack_deadline_seconds       = 60
  message_retention_duration = "604800s"
  retain_acked_messages      = true

  expiration_policy {
    ttl = ""
  }

  labels = local.common_labels
}

# Dead letter topic
resource "google_pubsub_topic" "dead_letter" {
  name = "${local.env_prefix}clinical-dead-letter"

  labels = local.common_labels
}

# =============================================================================
# BigQuery Datasets
# =============================================================================

resource "google_bigquery_dataset" "clinical_raw" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}clinical_raw"
  friendly_name = "Clinical Raw Data"
  description   = "Raw clinical data ingested from source systems"
  location      = var.region

  default_table_expiration_ms = null

  labels = local.common_labels
}

resource "google_bigquery_dataset" "clinical_staging" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}clinical_staging"
  friendly_name = "Clinical Staging"
  description   = "Transformed and cleaned clinical data"
  location      = var.region

  labels = local.common_labels
}

resource "google_bigquery_dataset" "clinical_warehouse" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}clinical_warehouse"
  friendly_name = "Clinical Data Warehouse"
  description   = "Star schema dimensional model for analytics"
  location      = var.region

  labels = local.common_labels
}

resource "google_bigquery_dataset" "feature_store" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}feature_store"
  friendly_name = "ML Feature Store"
  description   = "Computed features for ML models"
  location      = var.region

  labels = local.common_labels
}

resource "google_bigquery_dataset" "clinical_ml" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}clinical_ml"
  friendly_name = "Clinical ML Models"
  description   = "BigQuery ML models and training data"
  location      = var.region

  labels = local.common_labels
}

resource "google_bigquery_dataset" "monitoring" {
  dataset_id    = "${replace(local.env_prefix, "-", "_")}monitoring"
  friendly_name = "Pipeline Monitoring"
  description   = "Data quality and pipeline monitoring metrics"
  location      = var.region

  labels = local.common_labels
}

# =============================================================================
# BigQuery Tables
# =============================================================================

# Data Quality Metrics Table
resource "google_bigquery_table" "data_quality_metrics" {
  dataset_id = google_bigquery_dataset.monitoring.dataset_id
  table_id   = "data_quality_metrics"

  time_partitioning {
    type  = "DAY"
    field = "check_timestamp"
  }

  schema = jsonencode([
    {
      name = "check_timestamp"
      type = "TIMESTAMP"
      mode = "REQUIRED"
    },
    {
      name = "data_source"
      type = "STRING"
      mode = "REQUIRED"
    },
    {
      name = "record_count"
      type = "INTEGER"
      mode = "NULLABLE"
    },
    {
      name = "hr_completeness"
      type = "FLOAT"
      mode = "NULLABLE"
    },
    {
      name = "sbp_completeness"
      type = "FLOAT"
      mode = "NULLABLE"
    },
    {
      name = "hr_anomaly_count"
      type = "INTEGER"
      mode = "NULLABLE"
    }
  ])

  labels = local.common_labels
}

# Pipeline Alerts Table
resource "google_bigquery_table" "pipeline_alerts" {
  dataset_id = google_bigquery_dataset.monitoring.dataset_id
  table_id   = "pipeline_alerts"

  time_partitioning {
    type  = "DAY"
    field = "timestamp"
  }

  schema = jsonencode([
    {
      name = "alert_id"
      type = "STRING"
      mode = "REQUIRED"
    },
    {
      name = "severity"
      type = "STRING"
      mode = "REQUIRED"
    },
    {
      name = "title"
      type = "STRING"
      mode = "REQUIRED"
    },
    {
      name = "message"
      type = "STRING"
      mode = "NULLABLE"
    },
    {
      name = "pipeline_name"
      type = "STRING"
      mode = "NULLABLE"
    },
    {
      name = "metric_name"
      type = "STRING"
      mode = "NULLABLE"
    },
    {
      name = "current_value"
      type = "FLOAT"
      mode = "NULLABLE"
    },
    {
      name = "threshold_value"
      type = "FLOAT"
      mode = "NULLABLE"
    },
    {
      name = "timestamp"
      type = "TIMESTAMP"
      mode = "REQUIRED"
    },
    {
      name = "acknowledged"
      type = "BOOLEAN"
      mode = "NULLABLE"
    }
  ])

  labels = local.common_labels
}

# =============================================================================
# Service Accounts
# =============================================================================

resource "google_service_account" "dataflow_worker" {
  account_id   = "${local.env_prefix}dataflow-worker"
  display_name = "Dataflow Worker Service Account"
  description  = "Service account for Dataflow pipeline workers"
}

resource "google_service_account" "composer_worker" {
  account_id   = "${local.env_prefix}composer-worker"
  display_name = "Cloud Composer Worker Service Account"
  description  = "Service account for Cloud Composer/Airflow"
}

resource "google_service_account" "vertex_ai" {
  account_id   = "${local.env_prefix}vertex-ai"
  display_name = "Vertex AI Service Account"
  description  = "Service account for Vertex AI model training and serving"
}

# =============================================================================
# IAM Bindings
# =============================================================================

# Dataflow Worker permissions
resource "google_project_iam_member" "dataflow_worker_roles" {
  for_each = toset([
    "roles/dataflow.worker",
    "roles/bigquery.dataEditor",
    "roles/bigquery.jobUser",
    "roles/pubsub.subscriber",
    "roles/pubsub.publisher",
    "roles/storage.objectAdmin",
  ])

  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.dataflow_worker.email}"
}

# Composer Worker permissions
resource "google_project_iam_member" "composer_worker_roles" {
  for_each = toset([
    "roles/composer.worker",
    "roles/bigquery.dataEditor",
    "roles/bigquery.jobUser",
    "roles/dataflow.developer",
    "roles/pubsub.publisher",
    "roles/storage.objectAdmin",
    "roles/aiplatform.user",
  ])

  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.composer_worker.email}"
}

# Vertex AI permissions
resource "google_project_iam_member" "vertex_ai_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/bigquery.dataViewer",
    "roles/bigquery.jobUser",
    "roles/storage.objectAdmin",
  ])

  project = var.project_id
  role    = each.key
  member  = "serviceAccount:${google_service_account.vertex_ai.email}"
}

# =============================================================================
# Cloud Composer (Airflow)
# =============================================================================

resource "google_composer_environment" "clinical_pipeline" {
  name   = "${local.env_prefix}clinical-pipeline-composer"
  region = var.region

  config {
    software_config {
      image_version = "composer-2.5.0-airflow-2.6.3"

      pypi_packages = {
        "apache-beam[gcp]"   = "==2.50.0"
        "great-expectations" = "==0.17.0"
        "xgboost"            = "==1.7.0"
        "scikit-learn"       = "==1.3.0"
        "pandas"             = "==2.0.0"
      }

      env_variables = {
        GCP_PROJECT_ID   = var.project_id
        GCP_REGION       = var.region
        STAGING_BUCKET   = google_storage_bucket.staging.name
        RAW_BUCKET       = google_storage_bucket.raw_data.name
        ML_BUCKET        = google_storage_bucket.ml_artifacts.name
      }
    }

    workloads_config {
      scheduler {
        cpu        = 2
        memory_gb  = 4
        storage_gb = 10
        count      = 1
      }
      web_server {
        cpu        = 2
        memory_gb  = 4
        storage_gb = 10
      }
      worker {
        cpu        = 4
        memory_gb  = 8
        storage_gb = 20
        min_count  = 1
        max_count  = 3
      }
    }

    environment_size = "ENVIRONMENT_SIZE_MEDIUM"

    node_config {
      service_account = google_service_account.composer_worker.email
    }
  }

  labels = local.common_labels

  depends_on = [
    google_project_service.required_apis,
    google_project_iam_member.composer_worker_roles
  ]
}

# =============================================================================
# Vertex AI Resources
# =============================================================================

resource "google_vertex_ai_featurestore" "clinical_features" {
  provider = google-beta

  name   = "${replace(local.env_prefix, "-", "_")}clinical_features"
  region = var.region

  online_serving_config {
    fixed_node_count = var.environment == "prod" ? 2 : 1
  }

  labels = local.common_labels

  depends_on = [google_project_service.required_apis]
}

# =============================================================================
# VPC Network (for security)
# =============================================================================

resource "google_compute_network" "clinical_vpc" {
  name                    = "${local.env_prefix}clinical-pipeline-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "clinical_subnet" {
  name          = "${local.env_prefix}clinical-pipeline-subnet"
  ip_cidr_range = "10.0.0.0/24"
  region        = var.region
  network       = google_compute_network.clinical_vpc.id

  private_ip_google_access = true
}

# =============================================================================
# Cloud Scheduler for periodic jobs
# =============================================================================

resource "google_cloud_scheduler_job" "feature_pipeline_trigger" {
  name        = "${local.env_prefix}trigger-feature-pipeline"
  description = "Triggers feature engineering pipeline every 4 hours"
  schedule    = "0 */4 * * *"
  time_zone   = "America/Chicago"

  pubsub_target {
    topic_name = google_pubsub_topic.pipeline_notifications.id
    data       = base64encode("{\"trigger\": \"feature_pipeline\"}")
    attributes = {
      pipeline = "feature_engineering"
    }
  }
}

resource "google_cloud_scheduler_job" "monitoring_trigger" {
  name        = "${local.env_prefix}trigger-monitoring"
  description = "Triggers pipeline monitoring every 15 minutes"
  schedule    = "*/15 * * * *"
  time_zone   = "America/Chicago"

  pubsub_target {
    topic_name = google_pubsub_topic.pipeline_notifications.id
    data       = base64encode("{\"trigger\": \"monitoring\"}")
    attributes = {
      pipeline = "monitoring"
    }
  }
}

# =============================================================================
# Outputs
# =============================================================================

output "raw_bucket_name" {
  description = "Name of the raw data bucket"
  value       = google_storage_bucket.raw_data.name
}

output "staging_bucket_name" {
  description = "Name of the staging bucket"
  value       = google_storage_bucket.staging.name
}

output "ml_artifacts_bucket_name" {
  description = "Name of the ML artifacts bucket"
  value       = google_storage_bucket.ml_artifacts.name
}

output "vitals_topic_name" {
  description = "Name of the vitals Pub/Sub topic"
  value       = google_pubsub_topic.clinical_vitals.name
}

output "composer_airflow_uri" {
  description = "Airflow web UI URI"
  value       = google_composer_environment.clinical_pipeline.config[0].airflow_uri
}

output "dataflow_service_account" {
  description = "Dataflow worker service account email"
  value       = google_service_account.dataflow_worker.email
}
