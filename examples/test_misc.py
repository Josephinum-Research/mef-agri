import os

from mef_agri.data.project import ProjectData
from mef_agri.farming.tasks import ProjectTasksExtension
from mef_agri.evaluation.db import EvalDB
from mef_agri.evaluation import EvalSetup
from mef_agri.models.zone import ZoneJR_V1
from mef_agri.models.crop import CropV2_EPIC

if __name__ == '__main__':
    pdir = os.path.join('/', 'home', 'andreas', 'devel', 'ettlinger')
    prj = ProjectTasksExtension(ProjectData(pdir, 'data'))
    edb = EvalDB(prj.project.directory)
    esetup = EvalSetup(edb, prj, 'stadlacker', 'z_2026-01-01_2026-12-21_01')
    esetup.initialize(ZoneJR_V1, CropV2_EPIC, 'first test')
