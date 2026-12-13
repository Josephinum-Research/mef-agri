from ......farming.crops import Crops
from ......evaluation.stats_utils import DISTRIBUTIONS


initial_states = {
    'biomass': {
        'value': 0.0,  # [t/ha]
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.01
        }
    }
}


default_parameters = {
    Crops.Maize.NAME: {
        'depth_max': {
            'value': 2.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.15,
                'lb': 1.3,
                'ub': 2.1
            }
        }
    },
    Crops.WinterWheat.NAME: {
        'depth_max': {
            'value': 2.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.15,
                'lb': 1.3,
                'ub': 2.1
            }
        }
    },
    Crops.WinterBarley.NAME: {
        'depth_max': {
            'value': 2.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.15,
                'lb': 1.3,
                'ub': 2.1
            }
        }
    },
    Crops.Soybean.NAME: {
        'depth_max': {
            'value': 2.0,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.15,
                'lb': 1.3,
                'ub': 2.1
            }
        }
    }
}
