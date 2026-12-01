from mef_agri.models.soil.model_swat import Soil_V2009_EPIC
from mef_agri.models.management.model_jr import Management


if __name__ == '__main__':
    soil = Soil_V2009_EPIC(model_name='soil')
    mgmt = Management(model_name='management')
    soil.model_tree.connnect(mgmt.model_tree)
    cands = soil.model_tree.find_model_ids_by_hints(
        ['soil', 'nutrient', 'nitrogen']
    )
    print(cands)