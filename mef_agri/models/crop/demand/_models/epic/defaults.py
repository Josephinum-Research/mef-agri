from ......farming.crops import Crops
from ......evaluation.stats_utils import DISTRIBUTIONS


default_parameters = {
    Crops.Maize.NAME: {
        'ncoeff1': {
            'value': 0.044,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff2': {
            'value': 0.0164,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff3': {
            'value': 0.0128,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.0005
            }
        }
    },
    Crops.WinterWheat.NAME: {
        'ncoeff1': {
            'value': 0.06,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff2': {
            'value': 0.0231,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff3': {
            'value': 0.0134,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.0005
            }
        }
    },
    Crops.WinterBarley.NAME: {
        'ncoeff1': {
            'value': 0.06,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff2': {
            'value': 0.0231,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff3': {
            'value': 0.013,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.0005
            }
        }
    },
    Crops.Soybean.NAME: {
        'ncoeff1': {
            'value': 0.0524,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff2': {
            'value': 0.032,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.002
            }
        },
        'ncoeff3': {
            'value': 0.0286,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.0005
            }
        }
    }
}
