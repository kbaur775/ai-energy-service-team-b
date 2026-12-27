# AI Service Design and Architecture Decision Record

**Project:** Appliances Energy Prediction, Team B
**Course:** AI Systems Architecture and MLOps, QAIRU. Assignment 1

| Member | Responsibility |
| :- | :- |
| Ilyas Magroyev | Design lead |
| Nursultan Yessenbek | Modelling lead |
| Kenzhe Kulsharova | Deployment lead |
| Zhassulan Tasbolatov | Monitoring lead |
| Bauyrzhan Kereibayev | Integration, QA and AI declaration |

# A. Decision and constraints

## A1. Decision maker, action and deadline

The decision maker is the operator of a residential building. Every hour the operator checks the forecast to see a consumption peak in advance and decides whether to shift flexible loads (EV charging, HVAC, water heaters). If the forecast is high, the operator delays EV charging first and, if needed, delays water heating or shifts the HVAC setpoint by 1–2 °C for one hour (assumption). If it is normal, nothing changes. For the 17:00–18:00 interval, the forecast is ready by 16:02 and the decision must be made before 17:00; otherwise there is no time to prepare for the peak.

## A2. Prediction target, unit and time horizon

The service predicts the total appliance energy use (Appliances) of one residential building, in Wh, over one 60-minute interval. The hourly value is the sum of six 10-minute records. A run at 16:00 predicts 17:00–18:00, where 17:00 is the start of the interval. We assume that the flexible loads add to this consumption; the dataset does not confirm that Appliances includes them.

## A3. Impact of both types of error

If the forecast is too low, the operator does not react, so the whole building risks a power cut and a higher bill. If it is too high, EV charging is delayed for no reason, which may upset residents. A low forecast is worse: a power cut affects the whole building, while a delayed charge can be completed later. We assume a higher peak tariff and a limited building power capacity.

## A4. Workload and time limit

The workload is one residential building and one forecast per hour: 24 forecasts per day, or 720 in a 30-day month. Each run reads the latest six 10-minute records to form the last complete hour, so the service receives 144 new records per day.

The end-to-end limit is **120 seconds**, counted from the trigger to the moment the operator can see the forecast. It covers data reading, validation, inference and delivery, and it is the same for the batch and online designs. For the 17:00–18:00 interval, a run triggered at 16:00 must deliver by 16:02. This leaves the operator 58 minutes before the 17:00 deadline.

The workload and the 120-second limit are design assumptions. The limit uses about 3% of the hour available for the decision (120 s ÷ 3,600 s).

## A5. Quality target, metric and baseline

- **Metric:** mean absolute error (MAE) in Wh per hour. It is in the same unit as the forecast, so the operator can read it as the average size of a miss.
- **Baseline:** naive persistence, which repeats the last complete observed hour. At 16:00 the last complete hour is 15:00–16:00, so that value becomes the forecast for 17:00–18:00.
- **Target:** MAE at least **10% lower** than the baseline on the same held-out hours.
- **Evaluation:** a chronological split. The first 80% of hours are for training and validation, and the last 20% are for testing. Rows are not shuffled, because shuffling would place future hours in the training set.

| **Quantity** | **Value** | **Status** |
| :- | :- | :- |
| Test period | 30 April to 27 May 2016, 658 hours | Measured |
| Baseline MAE on the test period | 245.4 Wh | Measured |
| Required model MAE (0.90 × 245.4) | 220.9 Wh or lower | Calculated target |
| Model MAE | Not available until training in Week 3 | Not measured |

We chose 10% because it follows the example in the assignment brief and gives a clear minimum gain over a method that needs no model. MAE treats high and low errors equally, but A3 states that a low forecast is worse. We will therefore also report the average size of under-forecasts as a secondary check.

# B. Data flow and interfaces

## B1. Dataset and meaning of one record

We use the **Appliances Energy Prediction** dataset from the UCI Machine Learning Repository [1], introduced by Candanedo et al. [2]. It is published under the CC BY 4.0 licence, so we may use it if we credit the source.

The data describe one low-energy house in Belgium. There are 19,735 records with no missing values, from 11 January to 27 May 2016 (about 4.5 months).

**One raw record is one 10-minute interval in that house.** It contains:

- a timestamp (date)
- appliance energy used in that interval (Appliances, Wh) and lighting energy (lights, Wh)
- temperature (T1–T9, °C) and relative humidity (RH_1–RH_9, %) from wireless sensors, averaged over 10 minutes. Sensor 6 is outdoors, on the north side of the house
- weather from Chièvres airport, interpolated from hourly readings to 10 minutes

**One modelling example is one hour.** The target is the sum of six consecutive Appliances values. We treat each timestamp as the start of its 10-minute interval (assumption). This gives 3,289 complete hours. Hourly use ranges from 170 to 3,650 Wh, with a mean of 586 Wh and a median of 380 Wh (measured).

**Limitation:** the data cover one house from January to May. They do not show summer, autumn or other buildings.

## B2. Available inputs and leakage risk

The data cutoff is the trigger time. A run at 16:00 may use only records for intervals that ended by 16:00, so the newest record is the one stamped 15:50. The cutoff is the same for both designs.

| **Input group** | **Fields** | **Unit** | **Why it is known at 16:00** |
| :- | :- | :- | :- |
| Past consumption | Hourly sums of Appliances and lights for hours that ended by 16:00 | Wh | Already metered |
| Indoor climate | T1–T5, T7–T9, RH_1–RH_5, RH_7–RH_9 | °C, % | Latest sensor reading |
| Outdoor climate | T6, RH_6, T_out, RH_out, Press_mm_hg, Windspeed, Visibility, Tdewpoint | °C, %, mm Hg, m/s, km | Latest reading, not a forecast |
| Calendar | Hour of day (sine and cosine) and day of week of the target interval | None | Known in advance |

**Excluded field (leakage): Appliances recorded after the cutoff.** For the 16:00 run, this means every value stamped 16:00 or later.

- Values from 17:00 to 17:50 add up to the target itself, so they reveal the answer.
- Values from 16:00 to 16:50 have not happened yet when the run starts, so they leak future information.

A model trained with these values would score very well offline and then fail in use, because the values do not exist at 16:00. To prevent this, we build every feature from records before the cutoff, use a lag of at least two hours for hourly consumption, and split the data by time.

We also drop rv1 and rv2. They are random numbers added by the dataset authors to test feature selection. They do not leak the answer, but they carry no useful signal.

## B3 and B4. Batch path and online path

Dashed boxes show the AI service boundary.

**Diagram 1. Scheduled batch (B3), triggered hourly on a fixed schedule. Estimated delivery: about 20 s.**

~~~mermaid
flowchart LR
  T["Timer / Cron<br/>runs every hour<br/>EXTERNAL"] --> D["Sensor DB<br/>meter and weather logs<br/>EXTERNAL"]
  D --> V
  subgraph S["AI SERVICE BOUNDARY"]
    V["1. Validation<br/>nulls and ranges<br/>+ feature assembly"] --> I["2. Inference<br/>predict next 60 min, Wh"] --> O["3. Output store<br/>write CSV / DB table"]
  end
  O --> U["Operator / Owner<br/>views dashboard and shifts<br/>EXTERNAL"]
  style S stroke-dasharray: 5 5
~~~

**Diagram 2. On-request online (B4), triggered on demand via API call. Estimated delivery: about 3 s per call.**

~~~mermaid
flowchart LR
  R["Operator request<br/>clicks Forecast now<br/>EXTERNAL"] --> A
  subgraph S["AI SERVICE BOUNDARY"]
    A["1. API request<br/>HTTP POST /predict"] --> F["2. Fetch data<br/>latest sensor reading<br/>external DB read"] --> V["3. Validation<br/>nulls and ranges"] --> I["4. Inference<br/>next 60 min, Wh"] --> P["5. Response<br/>HTTP JSON"]
  end
  P --> U["Operator / Owner<br/>acts in UI<br/>EXTERNAL"]
  style S stroke-dasharray: 5 5
~~~

## B5. Service boundary and external responsibilities

Inside the service boundary: data validation, feature assembly, the model, and forecast delivery (an output store in batch, an API online). Outside: the hourly scheduler, the sensor database, the BMS, and the operator. The service team is responsible for the scheduler; building maintenance is responsible for the sensors, their database and the BMS (assumption). The operator makes the final decision, and the BMS shifts loads only after the operator approves.

## B6. Data contract: fields, types, units and timestamps

| **Field** | **Input/Output** | **Type** | **Unit** | **Null** | **Description** |
| :- | :- | :- | :- | :- | :- |
| building_id | Input, Output | string | – | no | building identifier |
| timestamp_utc | Input | string (ISO 8601, UTC) | – | no | run start time and data cutoff |
| horizon_minutes | Input, Output | integer | min | no | length of the forecast interval |
| T_out_c | Input | float | °C | no | outdoor air temperature |
| RH_out_pct | Input | float | % | no | outdoor relative humidity |
| T_zone1_c | Input | float | °C | no | indoor air temperature, zone 1 |
| RH_zone1_pct | Input | float | % | no | indoor relative humidity, zone 1 |
| prev_appliances_wh | Input | float | Wh | no | appliance energy use in the last complete hour |
| forecast_for_utc | Output | string (ISO 8601, UTC) | – | no | start of the forecast hour |
| predicted_appliances_wh | Output | float | Wh | no | predicted appliance energy use for that hour |
| status | Output | string: ok / fallback | – | no | model forecast (ok) or baseline value (fallback) |
| source | Output | string: scheduled_batch / on_request_online | – | no | design that produced the forecast |

The contract is the same for both designs. All timestamps use the format YYYY-MM-DDTHH:MM:SSZ. Calendar features are derived from timestamp_utc. The other fields in B2 are candidate features and will be added to the contract if the trained model uses them.

All input fields are validated before inference (rules in B8), and output fields are checked before delivery. If validation fails, the model does not run and the service returns the naive persistence value with status "fallback". If prev_appliances_wh itself is missing or invalid, the service uses the last valid hourly value and raises an alert.

## B7. Example input, output and delivery method

**Transport Mechanisms:**

- **Scheduled Batch (Selected Primary Path):** Hourly cron job writes forecast rows to a structured database table / CSV file; the building operator dashboard reads it before the next 60-minute interval begins.
- **On-Request Online (Comparison Path):** Synchronous HTTP POST /predict request with JSON payload (Content-Type: application/json); returns the JSON forecast payload directly in the HTTP response body with "source": "on_request_online".

**Sample input**

~~~json
{
  "building_id": "res-building-01",
  "timestamp_utc": "2026-12-24T16:00:00Z",
  "horizon_minutes": 60,
  "features": {
    "T_out_c": 3.5,
    "RH_out_pct": 78.0,
    "T_zone1_c": 21.2,
    "RH_zone1_pct": 42.0,
    "prev_appliances_wh": 380.0
  }
}
~~~

**Sample output, status "ok"**

~~~json
{
  "building_id": "res-building-01",
  "forecast_for_utc": "2026-12-24T17:00:00Z",
  "horizon_minutes": 60,
  "predicted_appliances_wh": 450.0,
  "status": "ok",
  "source": "scheduled_batch"
}
~~~

**Sample output, status "fallback"**

~~~json
{
  "building_id": "res-building-01",
  "forecast_for_utc": "2026-12-24T17:00:00Z",
  "horizon_minutes": 60,
  "predicted_appliances_wh": 380.0,
  "status": "fallback",
  "source": "scheduled_batch"
}
~~~

Note: prev_appliances_wh: 380.0 is the aggregated 60-minute total (sum of six 10-minute records), not a single 10-minute reading. forecast_for_utc: "2026-12-24T17:00:00Z" denotes the start of the 17:00–18:00 UTC target interval (consistent with A1–A2 and C5).

## B8. Validation, failure response and owner

**Validation Rule:** Before inference, all required fields must be non-null and within valid bounds:

- T_out_c in [-40.0, 55.0] °C; T_zone1_c in [5.0, 40.0] °C
- RH_out_pct and RH_zone1_pct in [0.0, 100.0] %
- prev_appliances_wh >= 0.0 Wh
- timestamp_utc in ISO-8601 UTC format (YYYY-MM-DDTHH:MM:SSZ)

**Failure Response (Graceful Degradation):** If any check fails, do not run the model on corrupted data. Instead:

1. Do not apply the forecast to any automated scheduling; require manual building operator review for the next 60-minute interval.
2. Return the naive persistence fallback (predicted_appliances_wh = prev_appliances_wh) with "status": "fallback".
3. Raise a dashboard alert logging the failed field, value, and timestamp.

**Owner:** The **building operator** reviews the alert, decides whether to adjust flexible loads manually for that hour, and escalates recurring sensor faults for maintenance.

# C. Comparison and decision

## C1 and C2. Delivery time of both designs

- *Batch:* Data query & aggregation (15 s) + Inference execution (2 s) + Table write (3 s) = 20 s processing (estimated), plus up to ~58 min buffer/wait time before the 17:00–18:00 interval starts (well within the 120 s processing limit).
- *Online:* Single request roundtrip (2 s) + Dashboard render (1 s) = 3 s total (estimated).

## C3. Data freshness

Scheduled Batch (selected). The 16:00 run uses only records for intervals that ended by 16:00. The forecast for 17:00–18:00 is ready by 16:02, when the data is about 2 minutes old. The operator may decide at any time before 17:00, so the data can be up to 60 minutes old at the decision.

On-Request Online (alternative). The service reads the latest records when the operator sends a request. A request at 16:40 can use records up to 16:40 and returns a result in about 3 seconds (estimated). Actual freshness still depends on the 10-minute sensor interval and database delays.

Comparison. Online gives fresher temperature and humidity data late in the hour. Past consumption stays the same in both designs, because the last complete clock hour is still 15:00–16:00. Batch freshness is sufficient for a routine hourly decision, but it is weaker when conditions change suddenly (see C6).

## C4. Operational trade-off and its effect on the user

The main trade-off is the simplicity of batch against the fresher data of an always-available online endpoint.

Scheduled Batch runs 24 times per day for about 20 seconds, or about 8 minutes of processing per day (estimated). It needs only a scheduler, a job and an output table or CSV file.

On-Request Online must be available 24 hours per day, even when there are no requests. It also needs an API gateway, request handling and availability monitoring. We expect this to cost more to run and maintain, but we have not measured the costs (assumption).

For one building with a predictable hourly workload, the fresher data does not justify this overhead. We therefore choose Scheduled Batch.

## C5. Decision

We choose scheduled batch for a single residential building. The operator needs time for diagnostics: the result is ready by 16:02 and the decision is due by 17:00, which leaves a 58-minute buffer. This provides enough time to examine the issue and reach the right decision. Speed is not the deciding factor: the estimated 20 seconds for batch and 3 seconds for online are both well under the 120-second limit. Of the four failure types we compared (a one-off failure, an error in the batch code, a sensor or database fault, and an error in the model), a separate online service may help in only one where rerunning the batch does not: an error in the batch code. We can only assume the costs, but we expect maintaining an online service to be more expensive. The drawback is that the data becomes outdated by the end of the hour; C6 explains how we address this.

## C6. Main drawback and how we manage it

The main weakness of Scheduled Batch is the lack of on-demand visibility between runs. If the weather changes sharply at 16:20, the 16:00 forecast does not reflect it, and the operator may decide using outdated information.

We compensate with four measures:

1. Weather-change alert. The dashboard compares the latest T_out_c with the value used in the run and raises an alert if the difference exceeds 5 °C (assumption).
2. Manual trigger route. The operator can rerun the same batch job on demand. It takes about 20 seconds (estimated), uses the latest records and needs no always-on endpoint.
3. Fallback alert. If validation or inference fails, the service returns the baseline value with status "fallback" and raises a dashboard alert. The operator reviews it before making a decision.
4. Fault escalation. The operator escalates repeated sensor faults to building maintenance.

In all cases, the BMS shifts loads only after the operator approves. The remaining risk is that the operator misses an alert or does not rerun the job before the deadline.

## C7. Measurable condition for revisiting the choice

Scheduled Batch remains the primary design while both conditions below are within their limits. The thresholds are design assumptions and should be reviewed after deployment.

| **Trigger** | **Threshold** | **How it is measured** | **Action** |
| :- | :- | :- | :- |
| Ad-hoc demand | More than 10 ad-hoc load-shift requests per hour | Log of manual reruns | Move to Online, or to a hybrid design that keeps the hourly batch forecast |
| Batch duration | End-to-end time above 120 seconds | Run start and delivery timestamps | Run buildings in parallel first; if the limit is still exceeded, re-architect toward Online or a hybrid design |

At about 20 seconds per building, sequential processing reaches 120 seconds with 6 buildings and exceeds the limit with 7 (140 seconds, estimated). Online alone does not reduce the total computation, but it spreads requests over time instead of processing all buildings in one run.

# References

[1] L. Candanedo, "Appliances Energy Prediction," UCI Machine Learning Repository, 2017. [doi.org/10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G)

[2] L. M. Candanedo, V. Feldheim and D. Deramaix, "Data driven prediction models of energy use of appliances in a low-energy house," *Energy and Buildings*, vol. 140, pp. 81–97, 2017. [doi.org/10.1016/j.enbuild.2017.01.083](https://doi.org/10.1016/j.enbuild.2017.01.083)

# AI use declaration (level A2)

| Student | Date | Tool | Purpose | Advice used or rejected | How it was verified |
| :- | :- | :- | :- | :- | :- |
| Bauyrzhan Kereibayev | 22 Dec 2026 | Claude | Repository, empty template, explanation of the task | Used the repository structure and the empty template | Template compared with the assignment rubric |
| Bauyrzhan Kereibayev | 25 Dec 2026 | Claude | Finding contradictions between sections, alternatives for C5 | Used the list of contradictions, the comparison of failure cases and corrections of terms in the C5 text | The 17:00 question was agreed with the team in chat; times compared with C1 and C2 |
| Bauyrzhan Kereibayev | 26–27 Dec 2026 | Claude | Rubric check, assembling the sections into this file, converting the team diagram to Mermaid | Used the assembled file; section texts were not rewritten | Dataset figures recalculated from the original CSV file |
| Other team members | | | To be added by each member | | |
