from ......farming.crops import Crops
from ......evaluation.stats_utils import DISTRIBUTIONS


default_parameters = {
    Crops.Maize.NAME: {
        'harvest_index_max': {
            'value': 0.5,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.02,
                'lb': 0.4,
                'ub': 0.6
            }
        },
        'water_stress_influence': {
            'value': 0.05,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        }
    },
    Crops.WinterWheat.NAME: {
        'harvest_index_max': {
            'value': 0.42,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.02,
                'lb': 0.4,
                'ub': 0.5
            }
        },
        'water_stress_influence': {
            'value': 0.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        }
    },
    Crops.WinterBarley.NAME: {
        'harvest_index_max': {
            'value': 0.42,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.02,
                'lb': 0.4,
                'ub': 0.5
            }
        },
        'water_stress_influence': {
            'value': 0.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        }
    },
    Crops.Soybean.NAME: {
        'harvest_index_max': {
            'value': 0.31,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.02,
                'lb': 0.4,
                'ub': 0.5
            }
        },
        'water_stress_influence': {
            'value': 0.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        }
    }
}
