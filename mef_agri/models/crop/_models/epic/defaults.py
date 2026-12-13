from .....farming.crops import Crops
from .....evaluation.stats_utils import DISTRIBUTIONS


initial_states = {
    'biomass': {
        'value': 0.0,  # [t/ha]
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.05
        }
    }
}


default_parameters = {
    Crops.Maize.NAME: {
        'water_storage_max': {
            'value': 2.4,  # [ mm ] - deduced from winter wheat value
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.2
            }
        },
        'energy_conversion': {
            'value': 40.0,  # [( kg x m2 ) / (ha x MJ x day)]
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 1.0
            }
        },
        'critical_aeration_factor': {
            'value': 0.85,  # []
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        },
        'height_max': {
            'value': 2.5,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.1,
                'lb': 1.15,
                'ub': 1.5
            }
        },
        'frost_coeff1': {
            'value': 5.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'frost_coeff2': {
            'value': 15.05,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.3
            }
        },
        'cn_ratio_res': {
            'value': 50.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 3.
            }
        }
    },
    Crops.WinterWheat.NAME: {
        'water_storage_max': {
            'value': 1.2,  # [ mm ] - approx. max. values from [1] figures 4 and 5
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'energy_conversion': {
            'value': 35.0,  # [( kg x m2 ) / (ha x MJ x day)]
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 1.0
            }
        },
        'critical_aeration_factor': {
            'value': 0.85,  # []
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        },
        'height_max': {
            'value': 1.2,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.1,
                'lb': 1.15,
                'ub': 1.5
            }
        },
        'frost_coeff1': {
            'value': 5.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'frost_coeff2': {
            'value': 15.1,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.3
            }
        },
        'cn_ratio_res': {
            'value': 100.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 3.
            }
        }
    },
    Crops.WinterBarley.NAME: {
        'water_storage_max': {
            'value': 1.2,  # [ mm ] - approx. max. values from [1] figures 4 and 5
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'energy_conversion': {
            'value': 25.0,  # [( kg x m2 ) / (ha x MJ x day)]
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 1.0
            }
        },
        'critical_aeration_factor': {
            'value': 0.85,  # []
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        },
        'height_max': {
            'value': 1.2,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.1,
                'lb': 1.15,
                'ub': 1.5
            }
        },
        'frost_coeff1': {
            'value': 5.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'frost_coeff2': {
            'value': 15.1,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.3
            }
        },
        'cn_ratio_res': {
            'value': 100.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 3.
            }
        }
    },
    Crops.Soybean.NAME: {
        'water_storage_max': {
            'value': 1.2,  # [ mm ] - deduced from winterwheat
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'energy_conversion': {
            'value': 25.0,  # [( kg x m2 ) / (ha x MJ x day)]
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 1.0
            }
        },
        'critical_aeration_factor': {
            'value': 0.85,  # []
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.002,
                'lb': 0.0,
                'ub': 1.0
            }
        },
        'height_max': {
            'value': 1.5,
            'distr': {
                'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
                'std': 0.1,
                'lb': 1.15,
                'ub': 1.5
            }
        },
        'frost_coeff1': {
            'value': 5.01,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.1
            }
        },
        'frost_coeff2': {
            'value': 15.05,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 0.3
            }
        },
        'cn_ratio_res': {
            'value': 25.,
            'distr': {
                'distr_id': DISTRIBUTIONS.GAMMA_1D,
                'std': 3.
            }
        }
    }
}
