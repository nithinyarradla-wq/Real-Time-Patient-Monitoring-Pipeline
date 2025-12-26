# Terraform Variables for Clinical Risk Scoring Pipeline

variable "project_id" {
  description = "GCP Project ID"
  type        = string
  default     = "health-care-analytics"
}

variable "region" {
  description = "GCP Region"
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP Zone"
  type        = string
  default     = "us-central1-a"
}

variable "environment" {
  description = "Environment (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be dev, staging, or prod."
  }
}

variable "enable_composer" {
  description = "Whether to create Cloud Composer environment"
  type        = bool
  default     = true
}

variable "enable_vertex_ai" {
  description = "Whether to create Vertex AI resources"
  type        = bool
  default     = true
}

variable "dataflow_max_workers" {
  description = "Maximum number of Dataflow workers"
  type        = number
  default     = 10
}

variable "bigquery_data_retention_days" {
  description = "Number of days to retain BigQuery data"
  type        = number
  default     = 365
}

variable "alert_notification_emails" {
  description = "Email addresses for alert notifications"
  type        = list(string)
  default     = []
}
