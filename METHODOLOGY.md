# Methodology

## Overview

This project is built around a simple question: for each warehouse-product pair, can we choose better inventory settings without damaging service?

The system combines three pieces:

- a cleaned operational dataset
- an optimization layer that proposes a policy
- a replay layer that checks whether that policy would have worked on historical demand

The final recommendation is not based on optimization alone. A suggested policy must also survive replay.

## Data Preparation

The raw operational tables are first cleaned into a modeling dataset with one row per warehouse, product, and day.

From that daily table, we build a pair-level panel that summarizes the main behavior of each warehouse-product pair. This panel is used to describe the operating context of each item, including demand level, variability, stock behavior, production behavior, and inbound characteristics.

This gives the model two views of the problem:

- a daily view for replay and short-horizon optimization
- a pair-level view for policy scoring and interpretation

## Policy Design

For each warehouse-product pair, the system recommends three operating controls:

- reorder point
- safety stock
- production rate

The optimization step uses a mixed-integer model over a recent demand window. The goal is to find a policy that balances service protection against inventory and replenishment cost.

The model does not rely on a single raw volume signal. It also accounts for uncertainty, replenishment lead time, and the operational difficulty of serving a warehouse.

## Cost Logic

The optimization layer works with a transparent cost proxy made of three components:

- service cost
- holding cost
- replenishment or redistribution cost

This proxy is used to compare baseline and suggested policies in a consistent way.

The service component penalizes unmet demand. The holding component penalizes excess stock over time. The movement component penalizes replenishment activity and transport effort.

These proxy costs are useful for ranking policies, but they are still an approximation. They are not treated as the final source of truth.

## Replay Validation

After a policy is suggested, the system replays it against historical demand day by day.

Replay is important because a policy can look attractive in the proxy objective and still behave badly once applied to a realistic inventory path. The replay therefore measures what would have happened to:

- stockouts
- unmet demand
- average inventory

This replay step is the main guardrail of the project.

## Monte Carlo Uncertainty Validation

In addition to historical replay, the app includes a Monte Carlo module to stress-test deployed inventory policies under demand uncertainty.

The Monte Carlo simulation operates at pair level (one warehouse-product policy at a time) and evaluates the currently deployed controls:

- reorder point
- safety stock
- production rate

For each simulation run, demand is sampled over the horizon and inventory is evolved day by day with deterministic lead time, optional local production, and reorder logic aligned with the deployed policy.

The module reports risk and service outcomes such as:

- horizon stockout probability
- expected fill rate
- expected unmet quantity
- expected total demand
- average replenishment orders

To make uncertainty explicit, the simulation also reports 95% confidence intervals (CI95) for the main aggregate metrics.

This produces a practical uncertainty check before interpreting a recommendation as robust.

## Deployment Logic

The system distinguishes between:

- the suggested policy
- the deployed policy

The suggested policy is the raw output of the optimizer.

The deployed policy is what remains after replay validation. If the suggested policy underperforms the baseline on service, the system keeps the baseline instead of forcing deployment.

This is why some pairs are shown as `Baseline Retained`: the optimizer produced a candidate, but replay showed that it should not be adopted as-is.

## Implementation Choices

Some modeling choices are deliberate operational assumptions rather than purely mathematical results.

- **Production** is not fully paused in the suggested policy. The model keeps a minimum active production floor instead of recommending a full stop, reflecting the practical cost and disruption of shutting down and restarting factory activity.
- Suggested policies are not deployed **automatically**. Even when the optimizer finds a cheaper candidate on paper, replay can still reject it if service deteriorates versus the baseline.
- Historical network behavior is preserved during replay. This keeps the evaluation tied to observed operations rather than to an overly simplified standalone warehouse view.
- Optimization is run on a **recent demand window**, while policy scoring and business interpretation are read against the broader operating history. This helps keep optimization responsive without losing the larger context of the pair.
- Stockouts are weighted more heavily than simple cost minimization would suggest, because customer service and customer retention are treated as strategically important.

## Historical Network Behavior

The replay preserves the historical network flows already present in the data. In other words, the evaluation stays grounded in observed operations rather than assuming an isolated warehouse world.

This matters because inventory outcomes are shaped not only by local demand and local production, but also by how stock actually moved through the network in the historical record.

## Demo Structure

The project is presented through:

- a preprocessing notebook
- a policy-generation notebook or pipeline run
- a demo notebook for aggregate results
- a Streamlit app for pair-level exploration

The app is designed to show both the upside of the suggested policy and the reason a suggestion may be rejected at deployment.

## What This Approach Is Good At

This methodology is useful when:

- inventory policies need to be compared quickly across many warehouse-product pairs
- service quality matters as much as cost
- a proposed policy should be tested before being treated as deployable

It is especially helpful for separating policies that are merely optimistic on paper from policies that remain credible under replay.

## Current Boundaries

This is a decision-support system, not an autonomous planner.

It is strongest as a structured way to:

- generate candidate policies
- compare them consistently
- reject risky ones before deployment

The outputs should therefore be read as operational recommendations supported by optimization and replay, rather than as unquestionable prescriptions.

Monte Carlo results should be interpreted with the same scope discipline:

- they are pair-level uncertainty validation
- they are not a full network stochastic MILP re-optimization

In other words, the simulation quantifies robustness of deployed pair policies under uncertain demand, but it does not jointly re-optimize cross-warehouse network flows under uncertainty.

In the current version, some elements are intentionally outside scope or not enforced directly:

- labor costs for transport operations are not modeled explicitly
- perishability is not modeled explicitly
- sourcing suggestions are shown separately and are not embedded as direct policy controls
- the warehouse maximum-capacity field is not enforced as a hard optimization constraint because the dataset does not support treating it as reliable enough for that role
