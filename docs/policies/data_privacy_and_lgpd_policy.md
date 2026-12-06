# Data Privacy and LGPD Governance Policy

- **Document ID:** POL-PRV-007
- **Effective Date:** 2025-01-01
- **Owner:** Data Governance & DPO

## 1. LGPD Compliance Principles
All analytical queries and AI assistants operating on Olist Retail datasets must comply with Brazil's General Data Protection Law (**LGPD**, Law No. 13.709/2018):
- **Pseudonymization:** Customers are identified strictly by hashed `customer_id` and `customer_unique_id`. Full names, CPF/CNPJ numbers, street addresses, and raw phone numbers are excluded from the analytical warehouse.
- **Location Granularity:** Geolocation analytics may expose `customer_zip_code_prefix` (5-digit prefix), `customer_city`, and `customer_state` only.

## 2. AI Assistant Access Controls
- Internal BI agents have **read-only (`SELECT` / `WITH`)** access to the analytical schema (`orders`, `order_items`, `order_payments`, `order_reviews`, `customers`, `sellers`, `products`, `category_translation`).
- Write operations (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `COPY`, `ATTACH`) and external file reads are strictly prohibited.
- API keys, database connection strings, and credentials must never be included in prompts, responses, or trace logs.

## 3. Data Retention
- Order and fiscal NF-e records are retained for **5 years** to satisfy Brazilian tax regulations.
- Chat session memory is ephemeral (short-term session state) and purged after **24 hours** of inactivity.
