-- Walmart Sales Database (MySQL)
-- Run this file first, then import the CSV into staging_sales

CREATE DATABASE IF NOT EXISTS walmart_db;
USE walmart_db;

DROP VIEW IF EXISTS v_store_summary, v_monthly_sales, v_sales_details;
DROP TABLE IF EXISTS weekly_sales, weeks, stores, staging_sales;

-- Temporary table for the raw CSV data
CREATE TABLE staging_sales (
    Store        INT,
    Date         VARCHAR(30),
    Weekly_Sales DECIMAL(12,2),
    Holiday_Flag TINYINT,
    Temperature  DECIMAL(6,2),
    Fuel_Price   DECIMAL(6,3),
    CPI          DECIMAL(12,7),
    Unemployment DECIMAL(6,3)
);

CREATE TABLE stores (
    store_id INT PRIMARY KEY
);

-- One row per week (shared by all stores)
CREATE TABLE weeks (
    week_date    DATE PRIMARY KEY,
    year         SMALLINT NOT NULL,
    quarter      TINYINT  NOT NULL,
    month        TINYINT  NOT NULL,
    week_number  TINYINT  NOT NULL,
    holiday_flag BOOLEAN  NOT NULL
);

-- One row per store per week
CREATE TABLE weekly_sales (
    store_id     INT,
    week_date    DATE,
    weekly_sales DECIMAL(12,2) NOT NULL,
    temperature  DECIMAL(6,2),
    fuel_price   DECIMAL(6,3),
    cpi          DECIMAL(12,7),
    unemployment DECIMAL(6,3),
    PRIMARY KEY (store_id, week_date),
    FOREIGN KEY (store_id)  REFERENCES stores (store_id),
    FOREIGN KEY (week_date) REFERENCES weeks (week_date)
);
