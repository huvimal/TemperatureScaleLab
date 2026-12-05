# TemperatureScaleLab — measured local run

Synthetic binary classifier with intentionally amplified logits. Temperature fitted on separate calibration labels; ECE depends on fixed bins.

## Results

```json
{
  "selected_temperature": 2.9294871794871793,
  "uncalibrated": {
    "nll": 0.6413114259588543,
    "ece_10bins": 0.12433809923991351
  },
  "temperature_scaled": {
    "nll": 0.39462855002366837,
    "ece_10bins": 0.06302120508589604
  },
  "checks": [
    "Positive temperature preserves binary decisions",
    "Perfect probability has zero NLL"
  ],
  "scope": "Synthetic binary classifier with intentionally amplified logits. Temperature fitted on separate calibration labels; ECE depends on fixed bins."
}
```

Local experiment assertions passed. This does not establish production readiness or performance on real customer data. Source fingerprints and dependency versions are in results.json.
