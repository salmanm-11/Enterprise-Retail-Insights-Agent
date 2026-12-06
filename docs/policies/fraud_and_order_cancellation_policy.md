# Fraud Prevention and Order Cancellation Policy

- **Document ID:** POL-FRD-008
- **Effective Date:** 2025-01-01
- **Owner:** Trust, Safety & Fraud Risk

## 1. Automated Fraud Review Triggers
Orders entering `processing` or `invoiced` may be paused for manual risk verification if any of the following occur:
- First-time customer order exceeding **R$ 2,500.00** where billing zip prefix mismatches shipping state.
- More than **3 failed credit card authorization attempts** within 30 minutes on the same `customer_unique_id`.
- High-velocity gift voucher redemption exceeding **R$ 1,000.00** from newly created accounts (< 48 hours old).

## 2. Customer-Initiated Order Cancellation
- **Before `shipped` status:** Customers can cancel directly in the app for an immediate full refund.
- **After `shipped` status:** The order cannot be intercepted mid-transit; the customer should refuse delivery at the door or initiate a standard **7-day return** upon arrival.

## 3. Seller / Inventory Cancellation (`unavailable` or `canceled`)
- If a seller cannot fulfill an approved order within **48 business hours**, the order is marked `canceled` or `unavailable`, the customer receives a full refund plus a **R$ 15.00 convenience voucher**, and the seller's cancellation rate metric is penalized.
