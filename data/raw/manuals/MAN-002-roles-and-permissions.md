---
source_id: MAN-002
title: Roles and Permissions Reference
doc_type: manual
product_area: permissions
updated_at: 2026-03-03
owner: product-docs
---
# Roles and Permissions Reference

Every person in a workspace has exactly one role.

| Capability | Owner | Admin | Member | Guest |
|---|---|---|---|---|
| View projects they can access | Yes | Yes | Yes | Yes |
| Comment on tasks | Yes | Yes | Yes | Yes |
| Create and edit tasks | Yes | Yes | Yes | No |
| Upload files | Yes | Yes | Yes | No |
| Create projects | Yes | Yes | Yes | No |
| Invite and remove members | Yes | Yes | No | No |
| Manage integrations | Yes | Yes | No | No |
| View billing and invoices | Yes | No | No | No |
| Change plan or payment method | Yes | No | No | No |
| Delete or transfer the workspace | Yes | No | No | No |

## Notes
- A workspace has exactly one Owner. To hand over ownership, the Owner uses **Admin > Transfer ownership**.
- Guests are meant for clients and contractors who only need to follow progress. They do not use a paid seat but are limited by plan (see FAQ on guest limits).
- Changing a person from Guest to Member turns them into a paid seat.
- Admins can restore deleted projects from Trash, but only the Owner can change billing.
