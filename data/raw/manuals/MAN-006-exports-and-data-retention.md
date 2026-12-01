---
source_id: MAN-006
title: Exports and Data Retention
doc_type: manual
product_area: exports_data
updated_at: 2026-06-20
owner: product-docs
---
# Exports and Data Retention

## Exporting a project
Choose **... > Export** in a project and select CSV or PDF. Exports are available on all plans.

## Row limit
As of **version 4.2 (June 2026)** one export can include up to **50,000 rows**. Earlier versions allowed 10,000.

If you try to export more than 50,000 rows, the export fails with **error EXP-5003** (row limit exceeded). Filter by date range or status and export in several parts.

## Large exports
Exports of more than 10,000 rows run in the background. When ready, CloudDesk emails a download link to the person who requested it. The link is valid for **48 hours**. After that, the link shows **error EXP-5009** (link expired) and you must run the export again.

## Trash and deletion
Deleted projects and tasks go to **Trash**. Admins and Owners can restore them.
- Free, Team and Business: items stay in Trash for **30 days**.
- Enterprise: **90 days**.

After the Trash period, items are permanently deleted and cannot be recovered.

## Workspace deletion
Only the Owner can delete a workspace. Deleting a workspace removes all its data after the Trash period of the plan.
