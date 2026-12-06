# Customer Frequently Asked Questions (FAQ)

- **Document ID:** POL-FAQ-010
- **Effective Date:** 2025-01-01
- **Owner:** Customer Self-Service Team

## Q1: Can I change my delivery address after placing an order?
No. Once an order reaches `approved` or `invoiced` status, the shipping label and NF-e tax invoice cannot be altered. You must cancel the order (if not yet `shipped`) and place a new order with the updated zip code.

## Q2: Where do I download my NF-e (Nota Fiscal Eletrônica)?
Your NF-e XML and PDF become available in **My Orders** as soon as the seller updates the order status to `invoiced` or `shipped`.

## Q3: Can I split a purchase between a voucher and a credit card?
Yes. In `order_payments`, you can apply up to 2 store vouchers first and pay the remaining balance via `credit_card` or `debit_card` (minimum card charge R$ 10.00).

## Q4: Why was my order split into multiple deliveries?
Orders containing items from different `seller_id` partners are fulfilled independently from each seller's warehouse, which may produce different delivery dates even under a single `order_id`.

## Q5: Can I edit my product review score after submitting it?
Review comments and `review_score` (1 to 5) submitted in `order_reviews` can be edited **once** within **15 calendar days** of initial submission, after which they are locked for marketplace transparency.

## Q6: What happens if I miss the carrier delivery attempt?
Carriers perform up to **3 delivery attempts** on consecutive business days. After the third failed attempt, the package is held at the nearest postal/carrier agency for **7 calendar days** before returning to the seller.
