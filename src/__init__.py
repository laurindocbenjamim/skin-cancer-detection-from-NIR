from .factory import check_for_NaN_duplication_and_sanity
from .factory import plot_data, plot_to_check_outliers, plot_outlier_against_single_sample
from .factory import plot_preprocessed_data
from .factory import repair_isolate_spikes
from .pca_algorithm import PCACalcs
from .preprocessing import Absorbance, SNV, MSC, SavGol, Trim
from .qc import PCAOutlierDetector
from .evaluation import PLSDA
from .evaluation import metrics
from .evaluation import cross_validation_pipeline