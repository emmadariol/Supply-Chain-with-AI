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

### General Idea

For each warehouse-product pair, the system recommends three operating controls:

- reorder point
- safety stock
- production rate

The optimization step uses a mixed-integer model over a recent demand window. The goal is to find a policy that balances service protection against inventory and replenishment cost.

The model does not rely on a single raw volume signal. It also accounts for uncertainty, replenishment lead time, and the operational difficulty of serving a warehouse.

In practical terms, the policy is trying to answer three questions for each warehouse-product pair:

1. how early should replenishment be triggered
2. how much buffer should be kept to absorb uncertainty
3. how aggressively should local production be maintained or reduced

The objective combines three business priorities:

- protect service by penalizing unmet demand
- avoid excess stock by penalizing inventory held over time
- keep replenishment activity under control by penalizing supply movement

This means the optimizer is not simply trying to minimize stock. It is trying to find a more balanced operating point where service remains protected, inventory is less excessive, and replenishment decisions remain operationally realistic.

### Formalization

At a higher level, the optimization is a short-horizon inventory planning problem. For each warehouse-product pair, it chooses a reorder point, a safety stock level, and a production profile while respecting the basic flow of inventory over time.

In formal terms, for each warehouse $w$ and day $t$ in the optimization horizon, the model works with:

- policy variables such as reorder point $ROP_w$ and safety stock $SS_w$
- state and flow variables such as inventory $I_{w,t}$, production $P_{w,t}$, supplier replenishment $Q_{w,t}$, arrivals $A_{w,t}$, served demand $S_{w,t}$, and unmet demand $U_{w,t}$
- binary trigger variables that activate replenishment when inventory falls to the reorder region

The objective can be read as:

$$
\min \sum_{w,t} \left( h_w I_{w,t} + p_w U_{w,t} + c^{var}_w Q_{w,t} + c^{fix} z_{w,t} \right)
$$

where the terms represent, respectively, holding cost, service penalty, variable replenishment cost, and fixed replenishment-event cost.

The main constraints are:

1. service split: demand is either served or left unmet
2. inventory balance: next inventory depends on previous inventory, production, arrivals, and served demand
3. supplier lead-time logic: replenishment arrives only after the observed lead time
4. policy consistency: safety stock cannot be below the reorder point
5. trigger logic: replenishment is activated when inventory falls into the reorder region and restores stock toward the safety-stock target
6. capacity and non-negativity: production, inventory, unmet demand, and replenishment remain within feasible bounds
7. optional service requirement: total unmet demand must stay below the threshold implied by the target service level

This formalization is deliberately simple enough to remain interpretable, while still capturing the main operational trade-offs behind the recommended policy.

## Technical Stack

The optimization and evaluation workflow is implemented in Python.

The main components used are:

- `pandas` and `numpy` for data preparation, aggregation, and numerical handling
- `OR-Tools` for the mixed-integer optimization model
- `PuLP` for the separate import-export optimization explored in notebook `05`, used as a sourcing suggestion layer
- local parquet datasets as the operational input layer
- Streamlit for the interactive demo interface

The optimization layer is intentionally lightweight and transparent: `OR-Tools` is used to formulate and solve the model, while `pandas` and `numpy` are used to prepare the warehouse-product inputs and handle the supporting calculations around demand and inventory behavior. The mathematical model, replay logic, and cost calculations are project-specific and are not delegated to an external supply-chain package.

## Parameter Choices

The model depends on a small set of cost and service parameters that shape the trade-off between inventory reduction and operational protection.

The current parameter set used in the main policy run is:

- target service level: `0.97`
- stockout penalty multiplier: `5.0`
- holding rate per day: `0.0005`
- fixed replenishment cost: `150.0`
- variable cost per ton-km: `0.5`
- minimum transfer quantity: `1.0`
- isolation penalty weight: `0.5`
- lead-time normalizer days: `3.0`
- distance normalizer km: `400.0`
- MILP horizon days: `62`
- MILP time limit seconds: `60.0`

The most important choices behind this set are:

- the target service level, which keeps the model strict on demand coverage
- the stockout penalty, which is weighted more heavily than pure inventory reduction because customer service and retention are treated as a priority
- the daily holding rate, which discourages excess inventory over time without forcing unrealistic cuts
- the replenishment cost terms, which keep the model from creating artificial supply behavior just to reduce stock
- the optimization horizon, which is long enough to capture recent operating behavior without making the model too slow or too reactive to noise

These parameters were not chosen to force the lowest possible inventory outcome. They were chosen to produce policies that remain operationally credible once replayed on historical demand.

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

Replay results are evaluated at two levels: for each warehouse-product pair, and then aggregated by warehouse. This makes it possible to compare baseline and deployed performance both for individual items and for the warehouse as a whole.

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
- a Streamlit app for warehouse-level and pair-level exploration

The app is designed to show both the upside of the suggested policy and the reason a suggestion may be rejected at deployment. It can also summarize how many pairs in a warehouse are accepted or retained, and compare warehouse-wide baseline and deployed costs.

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

## Technical Trade-Offs

The current implementation makes a few deliberate trade-offs between modeling depth, speed, and clarity.

- the policy is built to stay interpretable, so the model focuses on the core inventory decisions instead of trying to capture every operational detail at once
- the optimization parameters themselves create a business trade-off: increasing the service penalty or target service level pushes the model toward more protective inventory, while increasing holding or replenishment cost pushes it toward leaner stock and fewer movements
- replay is used as a strong guardrail, which improves robustness but can reject aggressive recommendations that look attractive in the optimizer alone

Scalability was treated as a design concern, not an afterthought. The workflow separates expensive artifact generation from lightweight demo consumption, supports sample-network execution for iteration, reuses saved preprocessing outputs when possible, and parallelizes replay and optimization across independent SKU groups. This does not make the system infinitely scalable, but it shows that the implementation was structured with larger workloads in mind.
- the optimization horizon is recent rather than fully historical, which keeps runs practical but means the model emphasizes current behavior over long-term structure
- some business dimensions remain outside the core formulation, so the system is stronger as a decision-support tool than as a fully exhaustive digital twin

These trade-offs are intentional for the current stage of the project: they keep the system understandable, reproducible, and usable in a live demo, while leaving room for a richer implementation in future iterations.

## Future Implementation

The current system is intentionally focused, but there are three natural extensions for future versions:

- an advanced mode with sliders in Streamlit, so users can tune service and cost preferences based on their own operational priorities
- more adaptive production-rate logic, so production recommendations can react more flexibly to changing inventory and demand conditions
- direct import-export optimization between warehouses inside the main policy, instead of keeping sourcing suggestions as a separate layer

