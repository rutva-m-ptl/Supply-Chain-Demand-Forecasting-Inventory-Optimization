CREATE DATABASE IF NOT EXISTS supply_chain_db;
USE supply_chain_db;

-- 1. Top 10 SKUs at Highest Stockout Risk
SELECT sku, product_type, stock_levels, reorder_point, safety_stock, supplier_name
FROM cleaned_supply_chain
WHERE predicted_stockout_risk = 1
ORDER BY stock_levels ASC
LIMIT 10;

-- 2. Revenue & Defect Rate by Product Category
SELECT product_type,
       COUNT(sku) AS total_skus,
       SUM(number_of_products_sold) AS units_sold,
       ROUND(SUM(revenue_generated), 2) AS total_revenue,
       ROUND(AVG(defect_rates), 2) AS avg_defect_rate
FROM cleaned_supply_chain
GROUP BY product_type
ORDER BY total_revenue DESC;

-- 3. Supplier Reliability & Lead Time Ranking
SELECT supplier_name,
       COUNT(sku) AS sku_count,
       ROUND(AVG(supplier_lead_time), 1) AS avg_lead_time_days,
       ROUND(AVG(defect_rates), 2) AS avg_defect_pct,
       ROUND(AVG(manufacturing_costs), 2) AS avg_mfg_cost
FROM cleaned_supply_chain
GROUP BY supplier_name
ORDER BY avg_defect_pct ASC;