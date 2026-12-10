# Meridian Labs — Engineering Handbook (2026)

## Work Schedule and Locations
Meridian Labs operates as a hybrid-first engineering organization with hubs in Bengaluru, Berlin, and Austin. Core collaboration hours are 10:00 to 15:00 local time, Tuesday through Thursday. Mondays and Fridays are designated deep-work days with no recurring internal meetings.

## Time Off and Sabbaticals
Every full-time engineer receives 24 days of paid time off (PTO) per calendar year plus 12 regional public holidays. Unused PTO up to 8 days rolls over into the next calendar year. After 4 continuous years at Meridian Labs, employees unlock a 5-week paid sabbatical that must be scheduled at least 60 days in advance.

## Equipment and Learning Stipend
New hires receive a $3,200 workstation budget (laptop, monitor, and ergonomics) refreshed every 3 years. In addition, each engineer gets an annual $1,500 learning stipend covering books, courses, local compute hardware, and conference tickets. Receipts over $250 require manager sign-off in Expensify within 14 days.

## Release Windows and On-Call Policy
Production releases occur Monday through Thursday between 09:00 and 16:00 UTC. Friday deployments are frozen except for severity-1 security or data-loss hotfixes approved by the on-call engineering lead.

On-call rotations run for 7 days (Wednesday 10:00 UTC to Wednesday 10:00 UTC). Primary on-call engineers receive a $450 weekly stipend plus 1 recovery day off if paged between 22:00 and 06:00 local time. Target response SLAs are:
- SEV-1 (complete outage): acknowledge within 10 minutes, status page update within 20 minutes.
- SEV-2 (degraded service): acknowledge within 30 minutes.
- SEV-3 (minor defect): triage during the next business day.

## Security and Local AI Usage
Customer PII and production database dumps must never be pasted into third-party hosted LLM tools. Engineers working with sensitive logs or internal architecture notes should run approved local models through Ollama (such as qwen2.5-coder:7b for code analysis and nomic-embed-text for local retrieval).
