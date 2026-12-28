# Operational Incident Response Playbook

## 1. Severity Classification
- **P1 (Critical):** Complete ERP outage, warehouse dispatch halt, or confirmed security breach affecting all clients.
- **P2 (High):** Degraded order portal, partial supplier EDI failure, or billing export delay affecting multiple accounts.
- **P3 (Normal):** Isolated UI glitch, non-blocking reporting bug, or single-user access issue.

## 2. P1 Response Protocol
For any **P1 incident**, the on-call lead must open the **incident war-room within 30 minutes** of alert detection and send executive status updates every 60 minutes until resolution.

## 3. Post-Mortem and Recovery Targets
- **Post-mortem report:** A blameless root-cause post-mortem is due within **48 hours** of P1 or P2 closure.
- **ERP Disaster Recovery Objectives:** Recovery Point Objective (**RPO**) is **1 hour** and Recovery Time Objective (**RTO**) is **4 hours**.
