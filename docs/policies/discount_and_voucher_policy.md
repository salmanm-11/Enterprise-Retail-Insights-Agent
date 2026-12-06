# Discount, Voucher, and VIP Loyalty Policy

- **Document ID:** POL-LOY-004
- **Effective Date:** 2025-01-01
- **Owner:** Growth & CRM Team

## 1. VIP Loyalty Tiers
Eligibility is evaluated over a rolling **12-month** window of `delivered` orders:
- **Bronze Tier (0 to 4 orders):** Standard free-shipping thresholds; birthday R$ 15 voucher on orders >= R$ 100.
- **Silver Tier (5 to 11 orders or >= R$ 1,200 annual spend):** **5% discount** on select categories (`beleza_saude`, `cama_mesa_banho`, `esporte_lazer`) and free shipping above R$ 149 nationwide (excluding North bulky freight).
- **Gold Tier (12+ orders or >= R$ 3,000 annual spend):** **10% discount** on eligible marketplace items, **2-hour priority support SLA**, and free return pickup at home.

## 2. Coupon and Voucher Stacking Rules
- Customers may apply at most **1 promotional campaign coupon** per order.
- A promotional coupon **may** be stacked with **up to 2 store apology/gift vouchers** (`payment_type = 'voucher'`).
- VIP tier discounts apply automatically at checkout and **cannot** be stacked with sitewide flash-sale coupons (> 20% off).

## 3. Maximum Discount Cap
- Combined promotional discounts (excluding gift/refund vouchers purchased or earned via refunds) cannot exceed **35% of the item subtotal**, and discounts never apply to `freight_value` unless explicitly stated in a Free Shipping campaign.
