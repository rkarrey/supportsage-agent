---
source_id: MAN-004
title: Integrations Guide
doc_type: manual
product_area: integrations
updated_at: 2026-05-18
owner: product-docs
---
# Integrations Guide

## Availability by plan
| Integration | Free | Team | Business | Enterprise |
|---|---|---|---|---|
| Slack | No | Yes | Yes | Yes |
| Google Calendar | No | One-way | Two-way | Two-way |
| Zapier and webhooks | No | Yes | Yes | Yes |
| GitHub | No | No | Yes | Yes |
| REST API | No | No | Yes | Yes |

## Slack
Connect under **Admin > Integrations > Slack**. The connection is tied to the Slack account of the person who authorised it. If that person leaves the Slack workspace or is deactivated, the connection stops working and shows **error INT-4401** (authorisation expired). Another Admin must reconnect it.

## Google Calendar
Sync runs about every 15 minutes. Team is one-way (CloudDesk to Google). Business and above are two-way.

## Webhooks and Zapier
Webhooks send an HTTP POST when a task changes. If a webhook endpoint fails **10 times in a row**, CloudDesk disables the webhook automatically. Re-enable it under **Admin > Integrations > Webhooks** after fixing the endpoint.

## REST API
Available on Business and Enterprise. The rate limit is **100 requests per minute per workspace** on Business and 1,000 per minute on Enterprise. Requests over the limit return HTTP 429 with **error INT-4429**. Wait for the time given in the `Retry-After` header, then retry with exponential backoff.
