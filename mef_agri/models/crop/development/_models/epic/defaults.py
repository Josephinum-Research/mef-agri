from ......farming.crops import Crops
from ......evaluation.stats_utils import DISTRIBUTIONS


initial_states = {
    'heat_unit_index': {
        'value': 0.0,  # []
        'distr': {
            'distr_id': DISTRIBUTIONS.TRUNCNORM_1D,
            'std': 0.01,
            'lb': 0.0,
            'ub': 1.0
        }
    }
}


default_parameters = {
    Crops.Maize.NAME: {
    'temperature_base': {
        'value': 8.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'temperature_opt': {
        'value': 25.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'heat_units_pot': {
        'value': 2700.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 100.0
        }
    },
    'hufl_coeff1': {
        'value': 15.01,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.5
        }
    },
    'hufl_coeff2': {
        'value': 50.95,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 1.0
        }
    }
},
Crops.WinterWheat.NAME: {
    'temperature_base': {
        'value': 0.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'temperature_opt': {
        'value': 15.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'heat_units_pot': {
        'value': 1800.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 50.0
        }
    },
    'hufl_coeff1': {
        'value': 3.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.5
        }
    },
    'hufl_coeff2': {
        'value': 10.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 1.0
        }
    }
},
Crops.WinterBarley.NAME: {
    'temperature_base': {
        'value': 0.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'temperature_opt': {
        'value': 15.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'heat_units_pot': {
        'value': 1800.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 100.0
        }
    },
    'hufl_coeff1': {
        'value': 15.01,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.5
        }
    },
    'hufl_coeff2': {
        'value': 50.95,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 1.0
        }
    }
},
Crops.Soybean.NAME: {
    'temperature_base': {
        'value': 10.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'temperature_opt': {
        'value': 25.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.NORMAL_1D,
            'std': 0.5
        }
    },
    'heat_units_pot': {
        'value': 1200.0,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 100.0
        }
    },
    'hufl_coeff1': {
        'value': 15.01,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 0.5
        }
    },
    'hufl_coeff2': {
        'value': 50.95,
        'distr': {
            'distr_id': DISTRIBUTIONS.GAMMA_1D,
            'std': 1.0
        }
    }
}
}