from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.IFSelect import IFSelect_RetDone, IFSelect_ItemsByEntity
from OCC.Core.TopExp import TopExp_Explorer,topexp
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from OCC.Core.TopAbs import TopAbs_FACE,TopAbs_EDGE
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.StepRepr import StepRepr_RepresentationItem
from OCC.Core.TopoDS import topods,TopoDS_Face
import os
import h5py
from get_face_edge_info import get_brep_information,get_brep_information_no_pair
from write_h5_file import write_h5_file

class Read_Step_Model(object):
    def __init__(self):
        self.model_shape = None
        self.faces = []
        self.face_class = {}

    @staticmethod
    def _group_exists(h5_path, part_name):
        if not os.path.exists(h5_path):
            return False
        with h5py.File(h5_path, "r") as hf:
            return str(part_name) in hf

    @staticmethod
    def _remove_partial_group(h5_path, part_name):
        if not os.path.exists(h5_path):
            return
        with h5py.File(h5_path, "a") as hf:
            if str(part_name) in hf:
                del hf[str(part_name)]

    def read_step_with_labels(self,file_path):
        self.model_shape = None
        self.faces = []
        self.face_class = {}
        # stepB-rep
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"STEP file does not exist: {file_path}")

        reader = STEPControl_Reader()
        status = reader.ReadFile(file_path)

        if status == IFSelect_RetDone:
            reader.TransferRoots()
            self.model_shape = reader.OneShape()  # 
        else:
            raise ValueError("Unable to read STEP file")

        treader = reader.WS().TransferReader()
        topo = TopologyExplorer(self.model_shape)
        self.faces = list(topo.faces())  # 

        self.face_class = {}  # 
        face_index = 0

        for face in self.faces:
            item = treader.EntityFromShapeResult(face, 1)
            if item is None:
                print(face)
                continue
            item = StepRepr_RepresentationItem.DownCast(item)
            face_name = item.Name().ToCString()     # ,
            if face_name:
                self.face_class[face_index] = face_name
                face_index += 1

    def get_face_index(self,face):
        index = 0
        for cur_face in self.faces:
            if face.IsEqual(cur_face):
                return index
            else:
                index += 1

    def get_AAG_information(self):

        # -
        Edge_face1_index = []
        Edge_face2_index = []

        edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(self.model_shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

        # 
        edge_exp = TopExp_Explorer(self.model_shape, TopAbs_EDGE)
        while edge_exp.More():
            edge = edge_exp.Current()

            # 
            faces = edge_face_map.FindFromKey(edge)
            face_number = faces.Size()  # 

            if face_number==0 or face_number!=2:  # 2
                edge_exp.Next()
                continue

             # x = TopTools_ListOfShape()
            # TopTools_ListOfShape.Value(faces,0)
            # faces = TopTools_ListOfShape().Append(faces)

            # 2
            face1_index = self.get_face_index(topods.Face(faces.First()))
            Edge_face1_index.append(face1_index)
            face2_index = self.get_face_index(topods.Face(faces.Last()))
            Edge_face2_index.append(face2_index)

            edge_exp.Next()

        self.Edge_index = [Edge_face1_index,Edge_face2_index]

    def check_face_in_map(self):
        # B-rep
        failure = False

        self.face_number = len(self.faces)        # 
        face_label_number = len(self.face_class)  # 

        if self.face_number != face_label_number:
            failure = True

        return failure

    def create_graphs(self, h5_path, step_path, part_name):
        group_existed_before = self._group_exists(h5_path, part_name)
        try:
            self.read_step_with_labels(step_path)
            self.get_AAG_information()
            if self.check_face_in_map():
                raise ValueError(f"Issue with face map: {step_path}")
            faces_dic, edges_dic, AAG, Edge_index, self.thickness_face_pair = get_brep_information(
                self.model_shape,
                self.face_class,
            )
            write_h5_file(h5_path, part_name, faces_dic, edges_dic, AAG, Edge_index)
            return True
        except Exception as error:
            if not group_existed_before:
                self._remove_partial_group(h5_path, part_name)
            raise RuntimeError(f"Failed to convert STEP with symmetry prior: {step_path}") from error

    def create_graphs_no_pair(self, h5_path, step_path, part_name):
        group_existed_before = self._group_exists(h5_path, part_name)
        try:
            self.read_step_with_labels(step_path)
            self.get_AAG_information()
            if self.check_face_in_map():
                raise ValueError(f"Issue with face map: {step_path}")
            faces_dic, edges_dic, AAG, Edge_index = get_brep_information_no_pair(
                self.model_shape,
                self.face_class,
            )
            write_h5_file(h5_path, part_name, faces_dic, edges_dic, AAG, Edge_index)
            return True
        except Exception as error:
            if not group_existed_before:
                self._remove_partial_group(h5_path, part_name)
            raise RuntimeError(f"Failed to convert STEP without symmetry prior: {step_path}") from error


