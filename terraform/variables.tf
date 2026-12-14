variable "github_owner" {
  description = "GitHub organization or user owning the open-source SwanGo repositories."
  type        = string
  default     = "Celio1878"
}

variable "github_repo_name" {
  description = "Target GitHub repository name."
  type        = string
  default     = "swango-services"
}

variable "manage_github_governance" {
  description = "Opt-in toggle to apply GitHub branch protection rules (CI + gitleaks)."
  type        = bool
  default     = false
}

variable "enable_free_cloud" {
  description = "Must remain false — SwanGo v2 is 100% zero-cloud and local-first."
  type        = bool
  default     = false
}
