import geopandas as gpd
from PyQt5.QtWidgets import (
    QGridLayout, QFileDialog, QPushButton, QFormLayout,QLabel, QLineEdit, 
    QDialog
)
from shapely.geometry import Polygon

from ..utils.widgets import BaseTab
from ..conn.msgs import Messages
from ....data.project import DBSchema as DBS, DBQueries
from ..project import ProjectDataGUI
from ....utils.misc import search_file
from ....utils.gpkg import SQLTable

class _TEXT:
    BTN_SELPRJ = 'select project-directory'
    BTN_NEWPRJ = 'create new project'
    BTN_CREATEPRJ = 'create'
    LBL_DBNAME = 'name of database'
    LBL_CRS = 'crs/epsg'
    LBL_SELPRJ_NONE = 'no project selected yet'
    LBL_SELPRJ_PATH = 'selected project: "{pp}"'
    DEF_DBNAME = 'project'
    DEF_FTBLNAME = 'fields'
    DEF_FCOLNAME = 'fname'
    DEF_CRS = '25833'
    DLG_NEWPRJ_TITLE = 'create new project'


class _ErrorDialogs:
    @staticmethod
    def no_gpkg_in_pdir():
        from ...gui import _CustomErrorDialog
        msg = 'No .gpkg available in the selected directory!'
        dlg = _CustomErrorDialog(msg)
        dlg.exec()

    @staticmethod
    def gpkg_exists_in_pdir():
        from ...gui import _CustomErrorDialog
        msg = 'A .gpkg already exists in the selected directory!'
        dlg = _CustomErrorDialog(msg)
        dlg.exec()

    @staticmethod
    def no_project_selected():
        from ...gui import _CustomErrorDialog
        msg = 'No project has been created or selected yet!'
        dlg = _CustomErrorDialog(msg)
        dlg.exec()

def select_prj_dir() -> str | None:
    fd = QFileDialog()
    fd.setWindowTitle('select project directory')
    fd.setFileMode(QFileDialog.FileMode.DirectoryOnly)
    fd.show()
    if fd.exec():
        return fd.selectedFiles()[0]
    else:
        return None


class NewProject(QDialog):
    def __init__(self):
        super().__init__()
        self._pp:str = None
        self._dbn:str = None

        # UI
        self.setWindowTitle(_TEXT.DLG_NEWPRJ_TITLE)
        self._ldb = QFormLayout()
        self._lbl_dbname = QLabel(_TEXT.LBL_DBNAME, self)
        self._inp_dbname = QLineEdit(self)
        self._inp_dbname.textChanged.connect(self._get_input_dbname)
        self._ldb.addRow(self._lbl_dbname, self._inp_dbname)
        self._lbl_crs = QLabel(_TEXT.LBL_CRS, self)
        self._inp_crs = QLineEdit(self)
        self._inp_crs.setText(_TEXT.DEF_CRS)
        self._inp_crs.setEnabled(False)  # NOTE make selectable later
        self._ldb.addRow(self._lbl_crs, self._inp_crs)
        self._btn_create = QPushButton(_TEXT.BTN_CREATEPRJ, self)
        self._btn_create.clicked.connect(self.accept)
        self._ldb.addRow(self._btn_create)
        self.setLayout(self._ldb)

    @property
    def project_directory(self) -> str:
        """
        :return: selected project directory
        :rtype: str
        """
        return self._pp
    
    @property
    def project_dbname(self) -> str:
        """
        :return: name of project-database
        :rtype: str
        """
        return self._dbn
    
    def _get_input_dbname(self):
        self._dbn = self._inp_dbname.text()

    def exec(self):
        pp_temp = select_prj_dir()
        if pp_temp is None:
            return

        self._pp = pp_temp
        return super().exec()


class ProjectTab(BaseTab):
    def __init__(self, parent, store):
        super().__init__(parent, store)
        # websocket stuff
        self.store.websocket_server.register_handler(
            self._add_field, Messages.GotDrawnField
        )
        self.store.websocket_server.register_handler(
            self._del_field, Messages.GotDeleteField
        )

        # initializing the layouts
        self._l = QGridLayout()  # left layout where user is interacting
        for ci in range(5):
            self._l.setColumnStretch(ci, 1)
        self._l.setRowStretch(0, 1)  # area to select existing project or create a new one
        self._l.setRowStretch(1, 1)  # empty space
        self._l.setRowStretch(2, 1)  # area where selected project path is shown
        self._l.setRowStretch(3, 1)  # empty space
        self._l.setRowStretch(4, 6)  # area where fields are listed

        # button to select existing project
        self._btn_selprj = QPushButton(_TEXT.BTN_SELPRJ, self)
        self._btn_selprj.clicked.connect(self._sel_project)
        self._l.addWidget(self._btn_selprj, 0, 1)
        self._btn_newprj = QPushButton(_TEXT.BTN_NEWPRJ, self)
        self._btn_newprj.clicked.connect(self._new_project)
        self._l.addWidget(self._btn_newprj, 0, 3)

        # show path of selected project
        self._lbl_selprj = QLabel(_TEXT.LBL_SELPRJ_NONE, self)
        self._l.addWidget(self._lbl_selprj, 2, 0, 1, 5)

        # add remaining stuff
        self.setLayout(self._l)

        # check if a project is manually provided by the user
        if self.store.project_path is not None:
            self.store.project_data = ProjectDataGUI(
                self._store.project_path,
                search_file(self._store.project_path, '.gpkg')
            )
            self._show_prjcont()

    def _show_prjcont(self):
        self._lbl_selprj.setText(
            _TEXT.LBL_SELPRJ_PATH.format(pp=self.store.project_data.directory)
        )
        if len(self.store.project_data.fields) > 0:
            fldInfo = Messages.SendFields()
            fldInfo.field_names = self.store.project_data.fields[
                DBS.COLS.TF.FNAME
            ].values.tolist()
            coords = []
            f3857 = self.store.project_data.fields.to_crs(
                epsg=3857, inplace=False
            )
            for fname in fldInfo.field_names:
                gdf = f3857[f3857[DBS.COLS.TF.FNAME] == fname]
                coords.append(gdf.geometry.get_coordinates().values.tolist())
            fldInfo.coordinates = coords
            self.store.websocket_server.send_messages(fldInfo)

    def _new_project(self):
        dlg = NewProject()
        if dlg.exec():
            dbn = search_file(dlg.project_directory, '.gpkg', which='first')
            if dbn is not None:
                _ErrorDialogs.gpkg_exists_in_pdir()
                return
            
            self.store.project_data = ProjectDataGUI(
                dlg.project_directory, dlg.project_dbname
            )
            self.store.project_data.initialize()
            self.store.project_data.create_tables()
            self.store.project_path = self.store.project_data.directory
            self._show_prjcont()

    def _sel_project(self):
        pdir = select_prj_dir()
        dbn = search_file(pdir, '.gpkg', which='first')
        if dbn is None:
            _ErrorDialogs.no_gpkg_in_pdir()
            return
        
        self.store.project_data = ProjectDataGUI(pdir, dbn)
        self.store.project_path = self.store.project_data.directory
        self._show_prjcont()

    def _add_field(self, msg:Messages.GotDrawnField):
        if self.store.project_data is None:
            _ErrorDialogs.no_project_selected()
            return
        
        gdf = gpd.GeoDataFrame(
            data={
                DBS.COLS.TF.FNAME: [msg.field_name],
                SQLTable.GEOM_COL_NAME: [Polygon(shell=msg.points[0])]
            },
            crs=msg.epsg
        )
        dbs = DBS()
        self.store.project_data.insert_from_gdf(dbs.table_fields.name, gdf)

    def _del_field(self, msg:Messages.GotDeleteField):
        if self.store.project_data is None:
            _ErrorDialogs.no_project_selected()
            return
        dbq = DBQueries(self.store.project_data)
        dbq.delfrom_fields_by_fname(msg.field_name)
