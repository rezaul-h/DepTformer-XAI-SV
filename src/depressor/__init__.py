# src/depressor/figures/__init__.py
from .style import use_paper_style
from .curves import plot_training_curves, plot_pr_curves, plot_deletion_curve
from .confusion import plot_confusion_matrix
from .thresholds import plot_threshold_grid
from .stability import plot_stability_summary
from .lime_viz import plot_lime_bars

from .fusion import (
    EnsembleConfig,
    EnsembleFusion,
    weight_search_random,
    macro_f1_multiclass,
    macro_f1_multilabel,
)
from .thresholds import (
    search_thresholds_grid,
    apply_thresholds,
)

from .runtime import XAIRuntime, XAIConfig
from .faithfulness import deletion_curve, deletion_auc
from .consistency import attribution_rank_corr, attribution_cosine
from .report import ExplanationRecord, ReportBuilder, save_json, save_html

from .styles import use_paper_style
from .savefig import savefig
from .plots import (
    plot_confusion_matrix,
    plot_pr_curves,
    plot_roc_curves,
    plot_metric_bars,
    plot_threshold_heatmap,
    plot_calibration_curve,
    plot_deletion_curve,
)

from .specs import AblationSpec, AblationGrid
from .runner import run_ablation_suite

# src/depressor/stats/__init__.py
from .bootstrap import bootstrap_ci_mean
from .randomization import paired_randomization_test
from .mcnemar import mcnemar_test
from .ttests import paired_ttest

# src/depressor/efficiency/__init__.py
from .profiler import (
    Stopwatch, profile_block, get_cuda_mem_bytes, reset_cuda_peak, get_cuda_peak_bytes,
    get_cpu_mem_bytes, count_parameters, count_trainable_parameters,
)
from .gpu import (
    nvml_is_available, nvml_device_count, nvml_snapshot,
)
from .flops import (
    flops_with_thop, approx_transformer_flops,
)
from .throughput import (
    bench_hf_model_inference,
)
from .report import (
    EfficiencyReport, save_report_json, load_report_json, summarize_cli_dict,
)

from .config import ServingConfig, load_serving_config
from .common import PredictorHub
