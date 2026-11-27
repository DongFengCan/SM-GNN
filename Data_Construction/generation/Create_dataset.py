import random
from itertools import combinations
from Create_features import (BaseSheet, FlangHole, Swelling, BendGroove, Rib, Rip, CommonHole, CommonGroove, Vent,
                            Array, ProfiledGroove, ProfiledArray, Bend, Roll, EarPlate, feature_grouper)
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCC.Display.SimpleGui import init_display
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_StepModelType
from OCC.Core.TCollection import TCollection_HAsciiString
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.STEPConstruct import stepconstruct

def ask_face_centroid(face):
    """Get the centroid of a B-Rep face."""
    mass_props = GProp_GProps()
    brepgprop.SurfaceProperties(face, mass_props)
    g_point = mass_props.CentreOfMass().Coord() # 
    coordinate = tuple(['{:.13f}'.format(i) for i in g_point])

    return coordinate

def centroid_list(faces):
    face_centroid = []
    for face in faces:
        point = ask_face_centroid(face)
        face_centroid.append(point)

    return face_centroid

def shape_with_fid_to_step(filename, shape, label_map):
    # step

    # filename: step.
    # shape: .
    # label_map: B-rep.
    # return: None

    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_StepModelType(0))

    finder_p = writer.WS().TransferWriter().FinderProcess()

    face_set = list(TopologyExplorer(shape).faces())

    loc = TopLoc_Location()
    for face in face_set:
        #item = stepconstruct_FindEntity(finder_p, face, loc)
        item = stepconstruct.FindEntity(finder_p, face, loc)
        if item is None:
            print(face)
            continue
        item.SetName(TCollection_HAsciiString(str(label_map[face])))

    writer.Write(filename)

class Part_Label_creator(object):
    def __init__(self):
        pass

    def create_features(self,flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_radius,
                 bend1_height, bend2_radius, bend2_length, bend3_radius, bend3_height, bend3_width, bend4_radius,
                 bend4_height, bend4_width, bend5_radius, bend5_length, bend5_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend_radius = float(bend_radius)  # 
        self.bend_height = float(bend_height)  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # 
        self.bend2_length = float(bend2_length)  # 
        self.bend3_radius = float(bend3_radius)  # 
        self.bend3_height = float(bend3_height)  # 
        self.bend3_width = float(bend3_width)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.bend4_width = float(bend4_width)  # 
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_length = float(bend5_length)  # 
        self.bend5_width = float(bend5_width)  # 

        # 
        self.base_sheet, self.flang_hole1, self.flang_hole2, self.swelling1, self.swelling2, self.bend_groove1,\
        self.bend_groove2, self.rib1, self.rib2, self.rip1, self.rip2, self.common_hole1, self.common_hole2,\
        self.common_groove1, self.common_groove2, self.vent1, self.vent2, self.array1, self.array2,\
        self.profiled_groove1, self.profiled_groove2, self.profiled_array1, self.profiled_array2,\
        self.bend1, self.bend2, self.roll1, self.roll2, self.ear_plate1, self.ear_plate2 =\
        feature_grouper(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                       self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius, self.bend2_length,
                       self.bend3_radius, self.bend3_height, self.bend3_width, self.bend4_radius, self.bend4_height,
                       self.bend4_width, self.bend5_radius, self.bend5_length, self.bend5_width).group_features()

        flang_hole = [self.flang_hole1, self.flang_hole2]
        swelling = [self.swelling1, self.swelling2]
        bend_groove = [self.bend_groove1, self.bend_groove2]
        rib = [self.rib1, self.rib2]
        rip = [self.rip1, self.rip2]
        common_hole = [self.common_hole1, self.common_hole2]
        common_groove = [self.common_groove1, self.common_groove2]
        vent = [self.vent1, self.vent2]
        array = [self.array1, self.array2]
        profiled_groove = [self.profiled_groove1, self.profiled_groove2]
        profiled_array = [self.profiled_array1, self.profiled_array2]
        bend = [self.bend1, self.bend2]
        roll = [self.roll1, self.roll2]
        ear_plate = [self.ear_plate1, self.ear_plate2]
        self.feature_list = [flang_hole, swelling, bend_groove, rib,
                             rip, common_hole, common_groove, vent, array, profiled_groove, profiled_array,
                             bend, roll, ear_plate]

    def get_one_part_model(self,index_combination=[]):

        self.index_combination = index_combination  # 
        part_model = self.base_sheet.feature_local()

        # 
        for index, feature in enumerate(self.feature_list):
            if 0 <= index <= 3:
                if index in self.index_combination:
                    random_x = random.randrange(2)  # 
                    common_feature = feature[random_x]
                    part_model = BRepAlgoAPI_Cut(part_model, common_feature.cut_flange())
                    part_model = BRepAlgoAPI_Fuse(part_model.Shape(), common_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

            elif 4 <= index <= 10:
                if index in self.index_combination:
                    random_y = random.randrange(2)
                    cut_feature = feature[random_y]
                    part_model = BRepAlgoAPI_Cut(part_model, cut_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

            elif 11 <= index <= 13:
                if index in self.index_combination:
                    random_z = random.randrange(2)
                    fuse_feature = feature[random_z]
                    part_model = BRepAlgoAPI_Fuse(part_model, fuse_feature.feature_local())
                    part_model = part_model.Shape()
                else:
                    pass

        return part_model

    def prepare_for_labels(self):
        # 
        faces0 = TopologyExplorer(self.base_sheet.flange_part()).faces()
        faces0_1 = TopologyExplorer(self.base_sheet.bend_part()).faces()
        faces0_2 = TopologyExplorer(self.base_sheet.cut_flange()).faces() # 
        faces1 = TopologyExplorer(self.flang_hole1.feature_local()).faces()
        faces2 = TopologyExplorer(self.flang_hole2.feature_local()).faces()  # 0
        faces3 = TopologyExplorer(self.swelling1.feature_local()).faces()
        faces4 = TopologyExplorer(self.swelling2.feature_local()).faces()  # 1
        faces5 = TopologyExplorer(self.bend_groove1.cut_flange()).faces()
        faces5_1 = TopologyExplorer(self.bend_groove1.bend_part()).faces()
        faces6 = TopologyExplorer(self.bend_groove2.cut_flange()).faces()
        faces6_1 = TopologyExplorer(self.bend_groove2.bend_part()).faces()  # 2
        faces7 = TopologyExplorer(self.rib1.feature_local()).faces()
        faces7_1 = TopologyExplorer(self.rib1.bend_part()).faces()
        faces8 = TopologyExplorer(self.rib2.feature_local()).faces()
        faces8_1 = TopologyExplorer(self.rib2.bend_part()).faces()  # 3
        faces9 = TopologyExplorer(self.rip1.feature_local()).faces()
        faces10 = TopologyExplorer(self.rip2.feature_local()).faces()  # 4
        faces11 = TopologyExplorer(self.common_hole1.feature_local()).faces()
        faces12 = TopologyExplorer(self.common_hole2.feature_local()).faces()  # 5
        faces13 = TopologyExplorer(self.common_groove1.feature_local()).faces()
        faces14 = TopologyExplorer(self.common_groove2.feature_local()).faces()  # 6
        faces15 = TopologyExplorer(self.vent1.feature_local()).faces()
        faces16 = TopologyExplorer(self.vent2.feature_local()).faces()  # 7
        faces17 = TopologyExplorer(self.array1.feature_local()).faces()
        faces18 = TopologyExplorer(self.array2.feature_local()).faces()  # 8
        faces19 = TopologyExplorer(self.profiled_groove1.feature_local()).faces()
        faces19_1 = TopologyExplorer(self.profiled_groove1.bend_part()).faces()
        faces20 = TopologyExplorer(self.profiled_groove2.feature_local()).faces()
        faces20_1 = TopologyExplorer(self.profiled_groove2.bend_part()).faces()  # 9
        faces21 = TopologyExplorer(self.profiled_array1.feature_local()).faces()
        faces21_1 = TopologyExplorer(self.profiled_array1.bend_part()).faces()
        faces22 = TopologyExplorer(self.profiled_array2.feature_local()).faces()
        faces22_1 = TopologyExplorer(self.profiled_array2.bend_part()).faces()  # 10
        faces23 = TopologyExplorer(self.bend1.bend_part()).faces()
        faces24 = TopologyExplorer(self.bend2.bend_part()).faces()  # 11
        faces25 = TopologyExplorer(self.roll1.feature_local()).faces()
        faces25_1 = TopologyExplorer(self.roll1.groove_part()).faces()
        faces26 = TopologyExplorer(self.roll2.feature_local()).faces()
        faces26_1 = TopologyExplorer(self.roll2.groove_part()).faces()  # 12
        faces27 = TopologyExplorer(self.ear_plate1.feature_local()).faces()
        faces27_1 = TopologyExplorer(self.ear_plate1.hole_part()).faces()
        faces28 = TopologyExplorer(self.ear_plate2.feature_local()).faces()
        faces28_1 = TopologyExplorer(self.ear_plate2.hole_part()).faces()  # 13

        base_centroid = centroid_list(faces0)
        self.f0 = centroid_list(faces1) + centroid_list(faces2)
        self.f1 = centroid_list(faces3) + centroid_list(faces4)
        self.f2 = centroid_list(faces5) + centroid_list(faces6) + centroid_list(faces0_2)
        self.f3 = centroid_list(faces7) + centroid_list(faces8)
        self.f4 = centroid_list(faces9) + centroid_list(faces10)
        self.f5 = centroid_list(faces11) + centroid_list(faces12) + centroid_list(faces27_1) + centroid_list(faces28_1)
        self.f6 = centroid_list(faces13) + centroid_list(faces14) + centroid_list(faces19) + centroid_list(faces20)\
             + centroid_list(faces25_1) + centroid_list(faces26_1)
        self.f7 = centroid_list(faces15) + centroid_list(faces16)
        self.f8 = centroid_list(faces17) + centroid_list(faces18) + centroid_list(faces21) + centroid_list(faces22)
        f9_1 = centroid_list(faces23) + centroid_list(faces24) + centroid_list(faces5_1) + centroid_list(faces6_1)\
               + centroid_list(faces7_1) + centroid_list(faces8_1) + centroid_list(faces19_1)\
               + centroid_list(faces20_1) + centroid_list(faces21_1) + centroid_list(faces22_1)\
               + centroid_list(faces0_1)
        res1 = list(set(f9_1) & set(base_centroid))
        self.f9 = list(set(f9_1) - set(res1))
        f10_1 = centroid_list(faces25) + centroid_list(faces26)
        res2 = list(set(f10_1) & set(base_centroid))
        self.f10 = list(set(f10_1) - set(res2))
        self.f11 = centroid_list(faces27) + centroid_list(faces28)

    def generate_label(self,new_part):
        faces29 = TopologyExplorer(new_part).faces()
        id_map = {}
        for i in faces29:
            point = ask_face_centroid(i)
            if point in self.f0:
                dic = {i: 0}        # 0
                id_map.update(dic)
            elif point in self.f1:
                dic = {i: 1}        # 1
                id_map.update(dic)
            elif point in self.f2:
                dic = {i: 2}        # 2   /
                id_map.update(dic)
            elif point in self.f3:
                dic = {i: 3}        # 3
                id_map.update(dic)
            elif point in self.f4:
                dic = {i: 4}        # 4
                id_map.update(dic)
            elif point in self.f5:
                dic = {i: 5}        # 5  /#13
                id_map.update(dic)
            elif point in self.f6:
                dic = {i: 6}        # 6  / # 9  /#12
                id_map.update(dic)
            elif point in self.f7:
                dic = {i: 7}        # 7
                id_map.update(dic)
            elif point in self.f8:
                dic = {i: 8}        # 8 /#10
                id_map.update(dic)
            elif point in self.f9:
                dic = {i: 9}        # 11 / # 9  /
                id_map.update(dic)
            elif point in self.f10:
                dic = {i: 10}       # 12
                id_map.update(dic)
            elif point in self.f11:
                dic = {i: 11}       # 13
                id_map.update(dic)
            else:
                dic = {i: 12}       # 
                id_map.update(dic)

        return id_map

class Create_dataset():
    def __init__(self, part_number):
        self.number = part_number

    def create_parts_with_h5_labels(self):
        index_list = []
        index_list1 = []
        index_list2 = []
        index_list3 = []

        '''
        Lists a, b and c correspond to different feature categories.
        [flang_hole, swelling, bend_groove, rib,
         rip, common_hole, common_groove, vent, array, profiled_groove, profiled_array,
         bend, roll, ear_plate]
        '''
        a = [0, 1, 2, 3]
        b = [4, 5, 6, 7, 8, 9, 10]
        c = [11, 12, 13]

        cur_part_num = 0
        Creator = Part_Label_creator()
        Creator.create_features(50, 90, 0.8, 3, 44, 4, 5, 3, 28, 2, 30, 60, 3, 25, 33,2.5, 17, 50)
        Creator.prepare_for_labels()

        # Compoundindex_combination=[]
        for num_1 in range(1, 5): #
            for i in combinations(a, num_1): # a num_1
                index_list1.extend(i)
                for num_2 in range(1, 8):
                    for j in combinations(b, num_2): # b
                        index_list2.extend(j)
                        for num_3 in range(1, 4):
                            for k in combinations(c, num_3): # c
                                index_list3.extend(k)
                                index_list = index_list1 + index_list2 + index_list3 # 

                                new_part = Creator.get_one_part_model(index_list)
                                face_label = Creator.generate_label(new_part)

                                shape_with_fid_to_step(f'data/SM_CAD_Model/{cur_part_num}.step',
                                                       new_part, face_label)  # step

                                print(index_list)
                                index_list3 = []

                                cur_part_num += 1
                                print(cur_part_num)
                                if cur_part_num>self.number:
                                    return

                        index_list2 = []
                index_list1 = []
            index_list = []

    def create_part_test(self):
        a = [0, 1, 2, 3]
        b = [4, 5, 6, 7, 8, 9, 10]
        c = [11, 12, 13]
        index_list = [5]  # 

        cur_part_num = 0
        Creator = Part_Label_creator()
        Creator.create_features(50, 90, 0.8, 3, 44, 4, 5, 3, 28, 2, 30, 60, 3, 25, 33, 2.5, 17, 50)
        Creator.prepare_for_labels()


        new_part = Creator.get_one_part_model(index_list)
        face_label = Creator.generate_label(new_part)

        shape_with_fid_to_step('data/SM_CAD_Model/test.step',
                               new_part, face_label)  # step

        display, start_display, add_menu, add_function_to_menu = init_display()  # 
        display.DisplayShape(new_part, update=True)

        display.FitAll()
        start_display()

