# ChurnGuard

## A Machine Learning Decision Support System for Telecom Customer Churn Prediction and Retention

### 1. Problem Statement

Telecommunication companies face significant challenges in retaining customers due to service dissatisfaction, pricing concerns, customer complaints, and competition. Losing existing customers can negatively affect company revenue and long-term profitability.

### 2. Proposed Solution

ChurnGuard is a machine learning-based decision support system designed to identify customers who are at risk of leaving a telecommunication company based on their historical service usage, subscription information, complaints, and customer characteristics.

### 3. Project Objective

The objective is to develop, compare, and evaluate multiple machine learning classification models to identify customers at risk of churn and support proactive customer retention decisions.

### 4. Intended Users

- Customer retention managers.
- Customer service departments.
- Marketing teams.
- Telecommunication company decision-makers.

### 5. Decision Support

The system supports decisions regarding which customers should receive proactive communication, service improvements, or retention offers.

### 6. Classification Type

Binary Classification:

- Class 0: Customer Retained.
- Class 1: Customer Churned.

### 7. Cost of Classification Errors

False Positive (FP): A customer who would remain with the company is incorrectly classified as being at risk of churn. This may result in unnecessary communication or retention expenses.

False Negative (FN): A customer who will leave the company is incorrectly classified as a retained customer. This may result in lost revenue and missed retention opportunities.

For experimental purposes, the following hypothetical costs are assumed:

- False Positive Cost: 20 NIS.
- False Negative Cost: 200 NIS.

These values are illustrative assumptions rather than actual financial data provided by the telecommunications company.

### 8. Decision Cost Function

Total Cost = (20 × FP) + (200 × FN)

The decision threshold will be selected using validation data to minimize the estimated classification cost.

### 9. Dataset

Dataset Name: Iranian Churn Dataset

Source: UCI Machine Learning Repository

Number of Records: 3,150

Number of Original Input Features: 13

Target Variable: Churn

### 10. System Limitations

The system provides decision support rather than guaranteed predictions. Its performance depends on data quality, feature availability, and the similarity between historical and future customer behavior. Generalization to other telecommunications companies requires further validation.