# Shipping and Delivery SLA Policy

- **Document ID:** POL-SHP-002
- **Effective Date:** 2025-01-01
- **Owner:** Logistics & Carrier Network Operations

## 1. Regional Delivery SLA Targets (Business Days After Dispatch)
| Region | Target Transit SLA | Free Shipping Threshold |
| :--- | :--- | :--- |
| **São Paulo Metro (SP Capital)** | 2 to 4 business days | R$ 149.00 |
| **Southeast Capitals (RJ, MG, ES)** | 3 to 6 business days | R$ 199.00 |
| **South Region (PR, SC, RS)** | 4 to 7 business days | R$ 199.00 |
| **Center-West (DF, GO, MT, MS)** | 5 to 9 business days | R$ 249.00 |
| **Northeast Capitals (BA, PE, CE, etc.)** | 6 to 12 business days | R$ 299.00 |
| **North Region (AM, PA, RO, etc.)** | 8 to 15 business days | R$ 349.00 |

## 2. Seller Dispatch Window
- Sellers must hand over orders to an approved carrier within **2 business days** (`48 business hours`) after payment confirmation (`order_approved_at`).
- Orders not dispatched within **4 business days** trigger an automated warning; orders unshipped after **7 business days** are eligible for automatic cancellation and full customer refund.

## 3. Late Delivery Compensation
- If a `delivered` order arrives **more than 5 business days** after `order_estimated_delivery_date`, the customer automatically receives a **R$ 20.00 apology voucher** valid for 90 days.
- If an order is delayed more than **10 business days** past the estimated date and remains in `shipped` status with no carrier scan for 5 days, Customer Support may proactively issue a full refund or replacement.

## 4. Bulky and Multi-Item Freight
- Categories such as `moveis_decoracao`, `moveis_escritorio`, and `eletrodomesticos` may incur specialized carrier surcharges in North and Northeast states due to dimensional weight rules.
