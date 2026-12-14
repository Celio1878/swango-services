output "deployment_mode" {
  description = "Active SwanGo deployment architecture."
  value       = "local-first-zero-cloud"
}

output "loopback_endpoint" {
  description = "Default local loopback endpoint for SwanGo Desktop Orchestrator."
  value       = "http://127.0.0.1:8020"
}
