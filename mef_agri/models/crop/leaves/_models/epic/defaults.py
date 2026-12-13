from ......farming.crops import Crops
from ......evaluation.stats_utils import DISTRIBUTIONS


initial_states = {
    'lai': {
        'value': 0.0,  # []
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.05
        }
    }
}


default_parameters = {
    Crops.Maize.NAME: {
        'lai_max': {
            'value': 6.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'hui_leaf_decline': {
            'value': 0.8,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        },
        'lai_regr_coeff': {
            'value': 1.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        }
    },
    Crops.WinterWheat.NAME: {
        'lai_max': {
            'value': 8.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'hui_leaf_decline': {
            'value': 0.8,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        },
        'lai_regr_coeff': {
            'value': 1.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        }
    },
    Crops.WinterBarley.NAME: {
        'lai_max': {
            'value': 8.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'hui_leaf_decline': {
            'value': 0.75,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        },
        'lai_regr_coeff': {
            'value': 1.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        }
    },
    Crops.Soybean.NAME: {
        'lai_max': {
            'value': 9.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'hui_leaf_decline': {
            'value': 0.6,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        },
        'lai_regr_coeff': {
            'value': 1.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.02
            }
        }
    }
}
