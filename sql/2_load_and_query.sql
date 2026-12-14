-- Run this file after importing the CSV
USE walmart_db;

-- Normalize Date whether imported as DD-MM-YYYY (raw CSV) or YYYY-MM-DD (cleaned CSV)
-- and fix swapped day/month when YYYY-MM-DD contains non-Friday dates
SET @has_bad_dates = (SELECT COUNT(*) FROM staging_sales
                      WHERE LEFT(Date, 10) NOT LIKE '__-__-____'
                        AND DAYOFWEEK(LEFT(Date, 10)) <> 6);

DROP TEMPORARY TABLE IF EXISTS clean_sales;
CREATE TEMPORARY TABLE clean_sales AS
SELECT Store,
       CASE
           WHEN LEFT(Date, 10) LIKE '__-__-____'
           THEN STR_TO_DATE(LEFT(Date, 10), '%d-%m-%Y')
           WHEN @has_bad_dates > 0 AND DAY(LEFT(Date, 10)) <= 12
           THEN STR_TO_DATE(DATE_FORMAT(LEFT(Date, 10), '%Y-%d-%m'), '%Y-%m-%d')
           ELSE CAST(LEFT(Date, 10) AS DATE)
       END AS week_date,
       Weekly_Sales, Holiday_Flag, Temperature, Fuel_Price, CPI, Unemployment
FROM staging_sales;

-- Fill the tables
INSERT INTO stores
SELECT DISTINCT Store FROM clean_sales;

INSERT INTO weeks
SELECT week_date, YEAR(week_date), QUARTER(week_date), MONTH(week_date),
       WEEK(week_date, 3), MAX(Holiday_Flag)
FROM clean_sales
GROUP BY week_date;

INSERT INTO weekly_sales
SELECT Store, week_date, Weekly_Sales, Temperature, Fuel_Price, CPI, Unemployment
FROM clean_sales;

-- Views
CREATE OR REPLACE VIEW v_sales_details AS
SELECT s.*, w.year, w.quarter, w.month, w.week_number, w.holiday_flag
FROM weekly_sales s
JOIN weeks w USING (week_date);

CREATE OR REPLACE VIEW v_store_summary AS
SELECT store_id,
       ROUND(AVG(weekly_sales), 2) AS avg_sales,
       MIN(weekly_sales) AS min_sales,
       MAX(weekly_sales) AS max_sales
FROM weekly_sales
GROUP BY store_id;

CREATE OR REPLACE VIEW v_monthly_sales AS
SELECT month, ROUND(AVG(weekly_sales), 2) AS avg_sales
FROM v_sales_details
GROUP BY month;

-- Check: expected 6435 rows, 45 stores, 143 weeks, 0 non-Friday
SELECT (SELECT COUNT(*) FROM weekly_sales) AS total_rows,
       (SELECT COUNT(*) FROM stores) AS total_stores,
       (SELECT COUNT(*) FROM weeks) AS total_weeks,
       (SELECT COUNT(*) FROM weeks WHERE DAYOFWEEK(week_date) <> 6) AS non_fridays;

-- Top 10 stores
SELECT * FROM v_store_summary ORDER BY avg_sales DESC LIMIT 10;

-- Sales by month
SELECT * FROM v_monthly_sales ORDER BY month;

-- Holiday vs normal weeks
SELECT holiday_flag, ROUND(AVG(weekly_sales), 2) AS avg_sales
FROM v_sales_details
GROUP BY holiday_flag;
