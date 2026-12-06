# Payment and Installments Policy

- **Document ID:** POL-PAY-003
- **Effective Date:** 2025-01-01
- **Owner:** Payments & Risk Engineering

## 1. Accepted Payment Methods
Olist Retail supports four primary payment types recorded in `order_payments`:
1. **`credit_card`**: Visa, Mastercard, Elo, Hipercard, and Amex.
2. **`boleto`**: Brazilian bank slip (`boleto bancário`), payable at any bank or mobile banking app.
3. **`voucher`**: Store credit, apology vouchers, and promotional gift vouchers.
4. **`debit_card`**: Online debit for partner Brazilian banks.

## 2. Installment Rules (`payment_installments`)
- **Minimum Installment Value:** Each installment must be at least **R$ 25.00**.
- **Interest-Free Installments:**
  - Orders under **R$ 150.00**: up to **3x** interest-free.
  - Orders between **R$ 150.00 and R$ 499.99**: up to **6x** interest-free.
  - Orders of **R$ 500.00 or more**: up to **10x** interest-free.
- **Extended Installments (11x to 12x):** Available for orders >= R$ 800.00 with a **1.99% monthly financing fee** borne by the customer.

## 3. Boleto Expiration & Approval
- A generated `boleto` remains valid for **2 business days**.
- Bank clearing takes **1 to 2 business days**. Unpaid boletos are automatically moved to `canceled` status after **3 business days**.

## 4. Split Payments (`payment_sequential`)
- Customers may combine a `voucher` with a `credit_card` or `debit_card`, or split across **up to 2 credit cards** on a single order. Each payment leg is recorded sequentially in `order_payments`.
