---
source_id: MAN-007
title: SSO and Security Guide
doc_type: manual
product_area: security
updated_at: 2026-04-15
owner: product-docs
---
# SSO and Security Guide

## Passwords
Passwords must be at least **12 characters**. Reset links are valid for 30 minutes. Workspaces that use SSO do not use CloudDesk passwords.

## Two-factor authentication (2FA)
Turn on 2FA under **Settings > Security** with an authenticator app. When you enable it, CloudDesk gives you **10 one-time recovery codes**. Store them safely. If you lose both your authenticator device and your recovery codes, contact support. Support verifies your identity, which takes about **1 business day**, and then resets 2FA.

## Single sign-on (SSO)
SAML 2.0 SSO is available on the **Enterprise** plan only. The Owner sets it up under **Admin > Security > SSO** using the identity provider's metadata. Provider-initiated and CloudDesk-initiated sign-in are both supported.

Common SSO problems:
- **Sign-in loop:** usually the **ACS URL** in the identity provider does not exactly match the one shown in CloudDesk, or the clocks differ by more than **5 minutes**.
- **User cannot reset password:** SSO users reset their password at the identity provider.

## SCIM provisioning
Enterprise workspaces can provision and deprovision users automatically with SCIM.

## Sessions
Sessions expire after 14 days of inactivity. Admins can sign a person out of all devices from **Admin > Members**.
