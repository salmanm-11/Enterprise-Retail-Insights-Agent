# Q4 Peak Season & Black Friday Post-Mortem Report

- **Document ID:** REP-Q4-017
- **Period:** Q4 Peak Season Review
- **Owner:** Marketplace Operations Leadership

## 1. Demand Surge & Fulfillment Impact
- Order volume peaked at **2.4x baseline daily volume** during Black Friday week, led by `relogios_presentes`, `beleza_saude`, and `informatica_acessorios`.
- Carrier capacity shortfalls in `RJ` and Northeast linehauls caused **11.4% of peak-week orders** to miss `order_estimated_delivery_date` by > 5 business days.

## 2. Review Score & Support Impact
- Late deliveries were the **#1 driver of 1-star and 2-star reviews** (`review_score` <= 2) during Q4, accounting for **68% of negative review comments**.
- Tier 1 support ticket volume jumped 2.8x, largely driven by "Where is my order?" inquiries and automatic R$ 20 late-delivery voucher redemptions.

## 3. Corrective Actions
1. Pre-allocate overflow linehaul trucks on the SP→RJ and SP→Recife corridors.
2. Temporarily extend `order_estimated_delivery_date` buffers by +2 business days during Black Friday week.
3. Enforce automatic seller catalog pause if a seller's dispatch backlog exceeds **3 business days**.
