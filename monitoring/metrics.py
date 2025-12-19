from typing import Dict, Any
import numpy as np
from scipy.stats import ks_2samp
from prometheus_client import Gauge, Counter, Histogram

# Prometheus Metrics Definitions
DRIFT_GAUGE = Gauge(
    "data_drift_score",
    "KS Test statistics for data drift detection",
    ["dataset", "feature"]
)

PREDICTION_COUNT = Counter(
    "prediction_count_total",
    "Total predictions made",
    ["model", "result"]
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latency of prediction requests",
    ["model"]
)

class DriftDetector:
    def __init__(self, reference_data: Dict[str, np.ndarray]):
        """
        reference_data: Dict mapping dataset_name -> DataFrame/Array of training data features
        """
        self.reference_data = reference_data

    def check_drift(self, dataset_name: str, current_batch: Dict[str, Any]) -> Dict[str, float]:
        """
        Checks drift between reference training data and current batch/single current sample.
        For a single sample, KS test isn't very meaningful, usually done on a batch.
        Here we assume current_batch is a collection of recent requests.
        """
        if dataset_name not in self.reference_data:
            return {}

        ref_df = self.reference_data[dataset_name]
        drift_scores = {}

        # Convert current_batch dict to something comparable if needed
        # Assuming current_batch is a dictionary of lists (collected features)
        
        for feature, values in current_batch.items():
            if feature in ref_df.columns:
                ref_values = ref_df[feature].values
                # KS Test (comparing distribution)
                try:
                    statistic, _ = ks_2samp(ref_values, values)
                    drift_scores[feature] = float(statistic)
                    DRIFT_GAUGE.labels(dataset=dataset_name, feature=feature).set(statistic)
                except Exception:
                    pass
        
        return drift_scores
