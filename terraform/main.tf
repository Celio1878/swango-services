# SwanGo Local-First Governance Terraform (SpeakOn pattern — zero cloud infrastructure provisioned by default).
# Existing legacy GCP resources are intentionally NOT managed or destroyed here until explicitly confirmed.

terraform {
  required_version = ">= 1.6.0"

  required_providers {
    github = {
      source  = "integrations/github"
      version = "~> 6.2"
    }
  }
}

provider "github" {
  owner = var.github_owner
}

resource "github_branch_protection" "main" {
  count         = var.manage_github_governance ? 1 : 0
  repository_id = var.github_repo_name
  pattern       = "main"

  enforce_admins = false

  required_status_checks {
    strict   = true
    contexts = ["ci", "gitleaks"]
  }
}
