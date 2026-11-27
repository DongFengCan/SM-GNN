from math import sin, cos, radians
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCC.Display.SimpleGui import init_display
from OCC.Core.gp import gp_Pnt, gp_Ax1, gp_Ax2, gp_Dir, gp_Circ, gp_Vec
from OCC.Core.GC import GC_MakeSegment, GC_MakeCircle, GC_MakeArcOfCircle
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace


class BaseSheet(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_radius,
                 bend1_height, bend2_radius, bend2_length, bend3_radius, bend3_height, bend3_width, groove1_length,
                 groove1_width, bend4_radius, bend4_height, bend4_width, groove2_length, groove2_width, bend5_radius,
                 bend5_length, bend5_width, groove3_length, groove3_width):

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
        self.groove1_length = float(groove1_length)  # 
        self.groove1_width = float(groove1_width)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.bend4_width = float(bend4_width)  # 
        self.groove2_length = float(groove2_length)  # 
        self.groove2_width = float(groove2_width)  # 
        self.bend5_angle = float(radians(70))  # 
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_length = float(bend5_length)  # 
        self.bend5_width = float(bend5_width)  # 
        self.groove3_length = float(groove3_length)  # 
        self.groove3_width = float(groove3_width)  # 

    def base_flange(self):  # 
        p1 = gp_Pnt(0., 0., 0.)  # 
        p2 = gp_Pnt(self.flange_length, 0., 0.)
        p3 = gp_Pnt(0., self.flange_width, 0.)
        p4 = gp_Pnt(self.flange_length, self.flange_width, 0.)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()  # 
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # 
        flange = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        return flange.Shape()

    def bend_part1(self):
        c1 = gp_Pnt(0., 0., self.bend_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # 
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., 0., 0.), gp_Pnt(0., 0., self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.flange_width, 0.))  # 

        c2 = gp_Pnt(self.flange_length, 0., self.bend1_radius)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.bend1_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.bend1_radius - self.flange_thickness)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90), radians(180), True)  # 
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90), radians(180), True)  # 
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        p3 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius)
        p4 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0., self.bend1_radius)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(self.flange_length, 0., 0.),
                                                    gp_Pnt(self.flange_length, 0., self.flange_thickness)).Value())
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., self.flange_width, 0.))  # 

        c3 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height)  # 
        circle5 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend2_radius)  # 
        circle6 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend2_radius - self.flange_thickness)  # 
        circle_arc5 = GC_MakeArcOfCircle(circle5, -radians(90), radians(0), True)  # 
        circle_arc6 = GC_MakeArcOfCircle(circle6, -radians(90), radians(0), True)  # 
        circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())  # 
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc6.Value())  # 
        p5 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius)
        p6 = gp_Pnt(self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness)
        p7 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius + self.bend1_height)
        p8 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0.,
                    self.bend1_radius + self.bend1_height)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())  # 
        circle_arc_w3 = BRepBuilderAPI_MakeWire(circle_arc_e5.Edge(), e5.Edge(), circle_arc_e6.Edge(), e6.Edge())
        circle_arc_f3 = BRepBuilderAPI_MakeFace(circle_arc_w3.Wire())  # 
        arc3 = BRepPrimAPI_MakePrism(circle_arc_f3.Face(), gp_Vec(0., self.flange_width, 0.))  # 
        bend_arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape()).Shape(), arc3.Shape())

        return bend_arc.Shape()

    def flange_part1(self):  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width, self.bend_radius)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, self.flange_width, self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # 
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), gp_Vec(0., 0., self.bend_height))  # 

        p5 = gp_Pnt(self.flange_length + self.bend1_radius, 0., self.bend1_radius)
        p6 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, 0., self.bend1_radius)
        p7 = gp_Pnt(self.flange_length + self.bend1_radius, self.flange_width, self.bend1_radius)
        p8 = gp_Pnt(self.flange_length + self.bend1_radius - self.flange_thickness, self.flange_width,
                    self.bend1_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # 
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), gp_Vec(0., 0., self.bend1_height))  # 

        inter_radius = self.bend2_radius - self.flange_thickness
        p9 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, 0.,
                    self.bend1_radius + self.bend1_height + self.bend2_radius)
        p10 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, 0.,
                     self.bend1_radius + self.bend1_height + inter_radius)
        p11 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, self.flange_width,
                     self.bend1_radius + self.bend1_height + self.bend2_radius)
        p12 = gp_Pnt(self.flange_length + self.bend1_radius + inter_radius, self.flange_width,
                     self.bend1_radius + self.bend1_height + inter_radius)
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        edge_flange_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e9, e10, e11, e12).Wire())  # 
        flange3 = BRepPrimAPI_MakePrism(edge_flange_f3.Face(), gp_Vec(self.bend2_length, 0., 0.))  # 
        flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape()).Shape(), flange3.Shape())
        bend_flange = BRepAlgoAPI_Fuse(flange.Shape(), self.base_flange())

        return bend_flange.Shape()

    def cut_flange(self):
        p1 = gp_Pnt(self.flange_length/2 - self.bend4_width/2 - self.groove2_width, 0., 0.)
        p2 = gp_Pnt(self.flange_length/2 - self.bend4_width/2 - self.groove2_width, self.groove2_length, 0.)
        p3 = gp_Pnt(self.flange_length/2 - self.bend4_width/2, self.groove2_length, 0)
        p4 = gp_Pnt(self.flange_length/2 - self.bend4_width/2, self.bend4_radius, 0.)
        p5 = gp_Pnt(self.flange_length/2 + self.bend4_width/2, self.bend4_radius, 0.)
        p6 = gp_Pnt(self.flange_length/2 + self.bend4_width/2, self.groove2_length, 0.)
        p7 = gp_Pnt(self.flange_length/2 + self.bend4_width/2 + self.groove2_width, self.groove2_length, 0.)
        p8 = gp_Pnt(self.flange_length/2 + self.bend4_width/2 + self.groove2_width, 0., 0.)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p1).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
        w1.Add(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        cut1 = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        inter_radius = self.bend2_radius - self.flange_thickness
        x1 = self.flange_length + self.bend1_radius + inter_radius + self.bend2_length
        z1 = self.bend1_radius + self.bend1_height + inter_radius
        p9 = gp_Pnt(x1, self.flange_width/2 - self.bend3_width/2 - self.groove1_width, z1)
        p10 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 - self.bend3_width/2 - self.groove1_width, z1)
        p11 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 - self.bend3_width/2, z1)
        p12 = gp_Pnt(x1 - self.bend3_radius, self.flange_width/2 - self.bend3_width/2, z1)
        p13 = gp_Pnt(x1 - self.bend3_radius, self.flange_width/2 + self.bend3_width/2, z1)
        p14 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 + self.bend3_width/2, z1)
        p15 = gp_Pnt(x1 - self.groove1_length, self.flange_width/2 + self.bend3_width/2 + self.groove1_width, z1)
        p16 = gp_Pnt(x1, self.flange_width/2 + self.bend3_width/2 + self.groove1_width, z1)  # 
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value()).Edge()
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p14).Value()).Edge()
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p15).Value()).Edge()
        e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p16).Value()).Edge()
        e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p9).Value()).Edge()  # 
        w2 = BRepBuilderAPI_MakeWire(e9, e10, e11, e12)
        w2.Add(BRepBuilderAPI_MakeWire(e13, e14, e15, e16).Wire())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        cut2 = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        y2 = self.flange_width / 2
        z2 = self.bend_radius + self.bend_height
        p17 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2 - self.groove3_width, z2)
        p18 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2 - self.groove3_width, z2 - self.groove3_length)
        p19 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2, z2 - self.groove3_length)
        p20 = gp_Pnt(-self.bend_radius, y2 - self.bend5_width / 2, z2 - self.bend5_radius)
        p21 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2, z2 - self.bend5_radius)
        p22 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2, z2 - self.groove3_length)
        p23 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2 + self.groove3_width, z2 - self.groove3_length)
        p24 = gp_Pnt(-self.bend_radius, y2 + self.bend5_width / 2 + self.groove3_width, z2)  # 
        e17 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p17, p18).Value()).Edge()
        e18 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p18, p19).Value()).Edge()
        e19 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p19, p20).Value()).Edge()
        e20 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p20, p21).Value()).Edge()
        e21 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p21, p22).Value()).Edge()
        e22 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p22, p23).Value()).Edge()
        e23 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p23, p24).Value()).Edge()
        e24 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p24, p17).Value()).Edge()  # 
        w3 = BRepBuilderAPI_MakeWire(e17, e18, e19, e20)
        w3.Add(BRepBuilderAPI_MakeWire(e21, e22, e23, e24).Wire())
        f3 = BRepBuilderAPI_MakeFace(w3.Wire())  # 
        cut3 = BRepPrimAPI_MakePrism(f3.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 
        cut_flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cut1.Shape(), cut2.Shape()).Shape(), cut3.Shape())

        return cut_flange.Shape()

    def bend_part(self):
        x1 = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y1 = self.flange_width / 2 - self.bend3_width / 2
        z1 = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x1 - self.bend3_radius, y1, z1 + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # 
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(x1, y1, z1 + self.bend3_radius)
        p2 = gp_Pnt(x1 - self.flange_thickness, y1, z1 + self.bend3_radius)
        p3 = gp_Pnt(x1 - self.bend3_radius, y1, z1)
        p4 = gp_Pnt(x1 - self.bend3_radius, y1, z1 + self.flange_thickness)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend3_width, 0.))  # 

        x2 = self.flange_length / 2 - self.bend4_width / 2
        c2 = gp_Pnt(x2, self.bend4_radius, self.flange_thickness - self.bend4_radius)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(1., 0., 0.)), self.bend4_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(1., 0., 0.)), self.bend4_radius - self.flange_thickness)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(0), radians(90), True)  # 
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)  # 
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        p5 = gp_Pnt(x2, 0., self.flange_thickness - self.bend4_radius)
        p6 = gp_Pnt(x2, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        p7 = gp_Pnt(x2, self.bend4_radius, self.flange_thickness)
        p8 = gp_Pnt(x2, self.bend4_radius, 0.)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())  # 
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(self.bend4_width, 0., 0.))  # 

        inter_radius = self.bend5_radius - self.flange_thickness
        y2 = self.flange_width / 2 - self.bend5_width / 2
        z2 = self.bend_radius + self.bend_height - self.bend5_radius
        c3 = gp_Pnt(self.bend5_radius - self.bend_radius, y2, z2)  # 
        circle5 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle6 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc5 = GC_MakeArcOfCircle(circle5, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc6 = GC_MakeArcOfCircle(circle6, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())  # 
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc6.Value())  # 
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z
        p9 = gp_Pnt(dx1 - self.bend_radius, y2, z2 + dz1)
        p10 = gp_Pnt(dx2 - self.bend_radius, y2, z2 + dz2)
        p11 = gp_Pnt(-self.bend_radius, y2, z2)
        p12 = gp_Pnt(self.flange_thickness - self.bend_radius, y2, z2)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value())  # 
        circle_arc_w3 = BRepBuilderAPI_MakeWire(circle_arc_e5.Edge(), e5.Edge(), circle_arc_e6.Edge(), e6.Edge())
        circle_arc_f3 = BRepBuilderAPI_MakeFace(circle_arc_w3.Wire())  # 
        arc3 = BRepPrimAPI_MakePrism(circle_arc_f3.Face(), gp_Vec(0., self.bend5_width, 0.))  # 
        arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape()).Shape(), arc3.Shape())
        bend_arc = BRepAlgoAPI_Fuse(arc.Shape(), self.bend_part1())

        return bend_arc.Shape()

    def flange_part(self):
        x1 = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y1 = self.flange_width / 2 - self.bend3_width / 2
        z1 = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        p1 = gp_Pnt(x1, y1, z1 + self.bend3_radius)
        p2 = gp_Pnt(x1 - self.flange_thickness, y1, z1 + self.bend3_radius)
        p3 = gp_Pnt(x1, y1 + self.bend3_width, z1 + self.bend3_radius)
        p4 = gp_Pnt(x1 - self.flange_thickness, y1 + self.bend3_width, z1 + self.bend3_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # 
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), gp_Vec(0., 0., self.bend3_height))  # 

        x2 = self.flange_length / 2 - self.bend4_width / 2
        p5 = gp_Pnt(x2, 0., self.flange_thickness - self.bend4_radius)
        p6 = gp_Pnt(x2, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        p7 = gp_Pnt(x2 + self.bend4_width, 0., self.flange_thickness - self.bend4_radius)
        p8 = gp_Pnt(x2 + self.bend4_width, self.flange_thickness, self.flange_thickness - self.bend4_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # 
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), gp_Vec(0., 0., -self.bend4_height))  # 

        inter_radius = self.bend5_radius - self.flange_thickness
        y2 = self.flange_width / 2 - self.bend5_width / 2
        z2 = self.bend_radius + self.bend_height - self.bend5_radius
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z
        p9 = gp_Pnt(dx1 - self.bend_radius, y2, z2 + dz1)
        p10 = gp_Pnt(dx2 - self.bend_radius, y2, z2 + dz2)
        p11 = gp_Pnt(dx1 - self.bend_radius, y2 + self.bend5_width, z2 + dz1)
        p12 = gp_Pnt(dx2 - self.bend_radius, y2 + self.bend5_width, z2 + dz2)
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        edge_flange_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e9, e10, e11, e12).Wire())  # 
        n1 = gp_Vec(self.bend5_length * sin(self.bend5_angle), 0., self.bend5_length * cos(self.bend5_angle))
        flange3 = BRepPrimAPI_MakePrism(edge_flange_f3.Face(), n1)  # 
        flange = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape()).Shape(), flange3.Shape())
        bend_flange = BRepAlgoAPI_Fuse(flange.Shape(), self.flange_part1())

        return bend_flange.Shape()

    def feature_local(self):
        bend1 = BRepAlgoAPI_Cut(self.flange_part(), self.cut_flange())
        bend = BRepAlgoAPI_Fuse(bend1.Shape(), self.bend_part())

        return bend.Shape()


class FlangHole(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height, hole_radius,
                 hole_depth, round_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.hole_x_position = self.flange_length/2  # y
        self.hole_z_position = self.flange_thickness - self.bend4_radius - self.bend4_height/2  # z
        self.hole_radius = float(hole_radius)  # 
        self.hole_depth = float(hole_depth)  # 
        self.round_radius = float(round_radius)  # 

    def cut_flange(self):
        origin = gp_Pnt(self.hole_x_position, 0., self.hole_z_position)  # 
        circle = gp_Circ(gp_Ax2(origin, gp_Dir(0., 1., 0.)), self.hole_radius + self.round_radius)  # 
        circle_circ = GC_MakeCircle(circle)
        circle_e = BRepBuilderAPI_MakeEdge(circle_circ.Value())
        circle_w = BRepBuilderAPI_MakeWire(circle_e.Edge())
        circle_f = BRepBuilderAPI_MakeFace(circle_w.Wire())
        flange = BRepPrimAPI_MakePrism(circle_f.Face(), gp_Vec(0., self.flange_thickness, 0.))  # 

        return flange.Shape()

    def feature_local(self):
        y = self.flange_thickness
        c1 = gp_Pnt(self.hole_x_position, y + self.round_radius,
                    self.hole_z_position + self.hole_radius + self.round_radius)
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(1., 0., 0.)), self.round_radius)
        circle1_arc = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        circle1_e = BRepBuilderAPI_MakeEdge(circle1_arc.Value())
        p1 = gp_Pnt(self.hole_x_position, y + self.round_radius, self.hole_z_position + self.hole_radius)
        p2 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position + self.hole_radius)
        p3 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position)
        p4 = gp_Pnt(self.hole_x_position, y, self.hole_z_position)
        p5 = gp_Pnt(self.hole_x_position, y, self.hole_z_position + self.hole_radius + self.round_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value())
        w1 = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        w1.Add(circle1_e.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        flang_hole = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p3, gp_Dir(0., 1., 0.)))  # 

        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(1., 0., 0.)), self.round_radius + self.flange_thickness)
        circle2_arc = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # 
        circle2_e = BRepBuilderAPI_MakeEdge(circle2_arc.Value())
        p6 = gp_Pnt(self.hole_x_position, y + self.round_radius,
                    self.hole_z_position + self.hole_radius - self.flange_thickness)
        p7 = gp_Pnt(self.hole_x_position, y + self.hole_depth,
                    self.hole_z_position + self.hole_radius - self.flange_thickness)
        p8 = gp_Pnt(self.hole_x_position, y + self.hole_depth, self.hole_z_position)
        p9 = gp_Pnt(self.hole_x_position, 0., self.hole_z_position)
        p10 = gp_Pnt(self.hole_x_position, 0., self.hole_z_position + self.hole_radius + self.round_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p9).Value())
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value())
        w2 = BRepBuilderAPI_MakeWire(e5.Edge(), e6.Edge(), e7.Edge(), e8.Edge())
        w2.Add(circle2_e.Edge())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        inter_hole = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p3, gp_Dir(0., 1., 0.)))  # 
        compound_fuse = BRepAlgoAPI_Fuse(self.cut_flange(), flang_hole.Shape())
        compound = BRepAlgoAPI_Cut(compound_fuse.Shape(), inter_hole.Shape())

        return compound.Shape()


class Swelling(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius, bend1_height, bend2_radius,
                 bend2_length, bend3_radius, bend3_height, bend3_width, swelling_radius, swelling_height, round_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # 
        self.bend2_length = float(bend2_length)  # 
        self.bend3_radius = float(bend3_radius)  # 
        self.bend3_height = float(bend3_height)  # 
        self.bend3_width = float(bend3_width)  # 
        self.swelling_y_position = self.flange_width/2  # y
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        self.swelling_z_position = z + self.bend3_height/2 + 1.0  # z
        self.swelling_radius = float(swelling_radius)  # 
        self.swelling_height = float(swelling_height)  # 
        self.round_radius = float(round_radius)  # 

    def cut_flange(self):  # 
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        origin = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position)
        circle = gp_Circ(gp_Ax2(origin, gp_Dir(1., 0., 0.)), self.swelling_radius + self.round_radius)  # 
        circle_circ = GC_MakeCircle(circle)
        circle_e = BRepBuilderAPI_MakeEdge(circle_circ.Value())
        circle_w = BRepBuilderAPI_MakeWire(circle_e.Edge())
        circle_f = BRepBuilderAPI_MakeFace(circle_w.Wire())
        flange = BRepPrimAPI_MakePrism(circle_f.Face(), gp_Vec(-self.flange_thickness, 0., 0.))  # 

        return flange.Shape()

    def feature_local(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        c1 = gp_Pnt(x + self.round_radius, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius + self.round_radius)
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.round_radius)
        circle1_arc = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # 
        circle1_e = BRepBuilderAPI_MakeEdge(circle1_arc.Value())
        decrement = self.round_radius + self.flange_thickness
        p1 = gp_Pnt(x + self.round_radius, self.swelling_y_position, self.swelling_z_position + self.swelling_radius)
        p2 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius)
        p3 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p4 = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position)
        p5 = gp_Pnt(x, self.swelling_y_position, self.swelling_z_position + self.swelling_radius + self.round_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value())
        w1 = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        w1.Add(circle1_e.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        bump_1 = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 

        p6 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p7 = gp_Pnt(x + self.swelling_height, self.swelling_y_position, self.swelling_z_position)
        p8 = gp_Pnt(x + self.swelling_height, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius - decrement)
        p9 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p9).Value())
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        c2 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                    self.swelling_z_position + self.swelling_radius - decrement)
        circle2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), decrement)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(0), radians(90), True)
        circle2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        r_outline1_w = BRepBuilderAPI_MakeWire(e5.Edge(), e6.Edge(), e7.Edge(), circle2_e.Edge())  # 
        r_outline1_f = BRepBuilderAPI_MakeFace(r_outline1_w.Wire())  # 
        round_1 = BRepPrimAPI_MakeRevol(r_outline1_f.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 
        bump = BRepAlgoAPI_Fuse(bump_1.Shape(), round_1.Shape())  # 

        circle3 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), decrement)
        circle3_arc = GC_MakeArcOfCircle(circle3, radians(180), radians(270), True)  # 
        circle3_e = BRepBuilderAPI_MakeEdge(circle3_arc.Value())
        p10 = gp_Pnt(x + self.round_radius, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        p11 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        p12 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p13 = gp_Pnt(x - self.flange_thickness, self.swelling_y_position, self.swelling_z_position)
        p14 = gp_Pnt(x - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius + self.round_radius)
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p11).Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value())
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p14).Value())
        w2 = BRepBuilderAPI_MakeWire(e8.Edge(), e9.Edge(), e10.Edge(), e11.Edge())
        w2.Add(circle3_e.Edge())
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        inter_hole_1 = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 

        p15 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position, self.swelling_z_position)
        p16 = gp_Pnt(x + self.swelling_height - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position)
        p17 = gp_Pnt(x + self.swelling_height - self.flange_thickness, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - decrement)
        p18 = gp_Pnt(x + self.swelling_height - decrement, self.swelling_y_position,
                     self.swelling_z_position + self.swelling_radius - self.flange_thickness)
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p16).Value())
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p18).Value())
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p17).Value())
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.round_radius)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)
        circle4_e = BRepBuilderAPI_MakeEdge(circle_arc4.Value())
        r_outline2_w = BRepBuilderAPI_MakeWire(e12.Edge(), e13.Edge(), e14.Edge(), circle4_e.Edge())  # 
        r_outline2_f = BRepBuilderAPI_MakeFace(r_outline2_w.Wire())  # 
        round_2 = BRepPrimAPI_MakeRevol(r_outline2_f.Face(), gp_Ax1(p3, gp_Dir(-1., 0., 0.)))  # 
        inter_hole = BRepAlgoAPI_Fuse(inter_hole_1.Shape(), round_2.Shape())  # 
        compound_fuse = BRepAlgoAPI_Fuse(self.cut_flange(), bump.Shape())
        compound = BRepAlgoAPI_Cut(compound_fuse.Shape(), inter_hole.Shape())

        return compound.Shape()


class BendGroove(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_angle,
                 bend1_radius, bend1_height, bend1_width, groove_length, groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend_radius = float(bend_radius)  # 
        self.bend_height = float(bend_height)  # 
        self.bend1_angle = float(radians(bend1_angle))  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend1_width = float(bend1_width)  # 
        self.groove_length = float(groove_length)  # 
        self.groove_width = float(groove_width)  # 

    def cut_flange(self):
        f_p1 = self.bend_radius + self.bend_height/2 - self.bend1_width/2 - 1.0
        f_p2 = self.bend_radius + self.bend_height/2 + self.bend1_width/2 - 1.0
        p1 = gp_Pnt(-self.bend_radius, self.flange_width, f_p1 - self.groove_width)
        p2 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p1 - self.groove_width)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p1)
        p4 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p1)
        p5 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p2)
        p6 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p2)
        p7 = gp_Pnt(-self.bend_radius, self.flange_width - self.groove_length, f_p2 + self.groove_width)
        p8 = gp_Pnt(-self.bend_radius, self.flange_width, f_p2 + self.groove_width)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p1).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)
        w2 = BRepBuilderAPI_MakeWire(e5, e6, e7, e8)
        w1.Add(w2.Wire())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        cut_flange = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 

        return cut_flange.Shape()

    def bend_part(self):
        f_p = self.bend_radius + self.bend_height / 2 - self.bend1_width / 2 - 1.0
        inter_radius = self.bend1_radius - self.flange_thickness
        c1 = gp_Pnt(self.bend1_radius - self.bend_radius, self.flange_width - self.bend1_radius, f_p)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.bend1_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180) - self.bend1_angle, radians(180), True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180) - self.bend1_angle, radians(180), True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = self.bend1_radius - self.bend1_radius * cos(self.bend1_angle)
        x2 = self.bend1_radius - inter_radius * cos(self.bend1_angle)  # x
        y1 = self.bend1_radius * sin(self.bend1_angle)
        y2 = inter_radius * sin(self.bend1_angle)  # y
        p1 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p)
        p2 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p)
        p3 = gp_Pnt(-self.bend_radius, self.flange_width - self.bend1_radius, f_p)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, self.flange_width - self.bend1_radius, f_p)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., self.bend1_width))  # 

        return bend_arc.Shape()

    def flange_part(self):
        inter_radius = self.bend1_radius - self.flange_thickness
        f_p = self.bend_radius + self.bend_height / 2 - self.bend1_width / 2 - 1.0
        x1 = self.bend1_radius - self.bend1_radius * cos(self.bend1_angle)
        x2 = self.bend1_radius - inter_radius * cos(self.bend1_angle)  # x
        y1 = self.bend1_radius * sin(self.bend1_angle)
        y2 = inter_radius * sin(self.bend1_angle)  # y
        p1 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p)
        p2 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p)
        p3 = gp_Pnt(x1 - self.bend_radius, self.flange_width - self.bend1_radius + y1, f_p + self.bend1_width)
        p4 = gp_Pnt(x2 - self.bend_radius, self.flange_width - self.bend1_radius + y2, f_p + self.bend1_width)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        edge_flange_w = BRepBuilderAPI_MakeWire(e1.Edge(), e2.Edge(), e3.Edge(), e4.Edge())
        edge_flange_f = BRepBuilderAPI_MakeFace(edge_flange_w.Wire())  # 
        n1 = gp_Vec(self.bend1_height * sin(self.bend1_angle), self.bend1_height * cos(self.bend1_angle), 0.)
        bend_flange = BRepPrimAPI_MakePrism(edge_flange_f.Face(), n1)  # 

        return bend_flange.Shape()

    def feature_local(self):
        narrow_bend = BRepAlgoAPI_Fuse(self.bend_part(), self.flange_part())  # 

        return narrow_bend.Shape()


class Rib(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius, bend1_height, bend2_radius,
                 bend2_length, bend3_radius, bend3_height, bend3_width, rib_length, rib_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # 
        self.bend2_length = float(bend2_length)  # 
        self.bend3_radius = float(bend3_radius)  # 
        self.bend3_height = float(bend3_height)  # 
        self.bend3_width = float(bend3_width)  # 
        self.rib_length = float(rib_length)  # 
        self.rib_width = float(rib_width)  # 
        self.rib_position = self.flange_width/2 - self.rib_width/2  # y

    def fuse_feature(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)
        p1 = gp_Pnt(x - self.flange_thickness, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p2 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.flange_thickness)
        p4 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        n1 = gp_Vec(0., self.rib_width - 2 * self.flange_thickness, 0.)
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), n1)  # 

        p5 = gp_Pnt(x - self.flange_thickness, self.rib_position + self.rib_width - self.flange_thickness,
                    z + self.bend3_radius)
        p6 = gp_Pnt(x, self.rib_position + self.rib_width - self.flange_thickness, z + self.bend3_radius)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p5).Value())
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p6).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value())
        fuse1_w = BRepBuilderAPI_MakeWire(e3.Edge(), e4.Edge(), e5.Edge(), e6.Edge())
        fuse1_f = BRepBuilderAPI_MakeFace(fuse1_w.Wire())  # 
        fuse1 = BRepPrimAPI_MakePrism(fuse1_f.Face(), gp_Vec(0., 0., self.rib_length))  # 

        p7 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.rib_width - self.flange_thickness,
                    z + self.flange_thickness)
        p8 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.rib_width - self.flange_thickness, z)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p7).Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p8).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value())
        fuse2_w = BRepBuilderAPI_MakeWire(e7.Edge(), e8.Edge(), e9.Edge(), e10.Edge())
        fuse2_f = BRepBuilderAPI_MakeFace(fuse2_w.Wire())
        fuse2 = BRepPrimAPI_MakePrism(fuse2_f.Face(), gp_Vec(-self.rib_length, 0., 0.))
        fuse = BRepAlgoAPI_Fuse(bend_arc.Shape(), fuse1.Shape())
        fuse_feature = BRepAlgoAPI_Fuse(fuse.Shape(), fuse2.Shape())

        return fuse_feature.Shape()

    def cut_flange(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        p1 = gp_Pnt(x - self.flange_thickness, self.rib_position, z + self.bend3_radius)
        p2 = gp_Pnt(x - self.flange_thickness, self.rib_position, z + self.bend3_radius + self.rib_length)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position, z + self.flange_thickness)
        p4 = gp_Pnt(x - self.bend3_radius - self.rib_length, self.rib_position, z + self.flange_thickness)
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value())
        w1 = BRepBuilderAPI_MakeWire(circle_arc1_e.Edge(), e1.Edge(), e2.Edge(), e3.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())
        rib_feature = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., self.rib_width, 0.))
        cut_flange = BRepAlgoAPI_Fuse(rib_feature.Shape(), self.fuse_feature())

        return cut_flange.Shape()

    def feature_local(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        p1 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius)
        p2 = gp_Pnt(x, self.rib_position + self.flange_thickness, z + self.bend3_radius + self.rib_length)
        p3 = gp_Pnt(x - self.bend3_radius, self.rib_position + self.flange_thickness, z)
        p4 = gp_Pnt(x - self.bend3_radius - self.rib_length, self.rib_position + self.flange_thickness, z)
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_arc1_e, e1, e2, e3).Wire())
        rib = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., self.rib_width - 2 * self.flange_thickness, 0.)).Shape()
        cut_feature = BRepAlgoAPI_Cut(self.cut_flange(), rib)

        return cut_feature.Shape()

    def bend_part(self):
        x = self.flange_length + self.bend1_radius + self.bend2_radius - self.flange_thickness + self.bend2_length
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness
        c1 = gp_Pnt(x - self.bend3_radius, y, z + self.bend3_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend3_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)  # 
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        segment1 = GC_MakeSegment(gp_Pnt(x, y, z + self.bend3_radius),
                                  gp_Pnt(x - self.flange_thickness, y, z + self.bend3_radius))
        segment2 = GC_MakeSegment(gp_Pnt(x - self.bend3_radius, y, z),
                                  gp_Pnt(x - self.bend3_radius, y, z + self.flange_thickness))
        e1 = BRepBuilderAPI_MakeEdge(segment1.Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(segment2.Value()).Edge()  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1, circle_arc_e2.Edge(), e2)
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend3_width, 0.))  # 
        bend_arc = BRepAlgoAPI_Fuse(BRepAlgoAPI_Cut(arc.Shape(), self.fuse_feature()).Shape(), self.feature_local())

        return bend_arc.Shape()


class Rip(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, rip_width, rip_depth):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.rip_width = float(rip_width)  # 
        self.rip_depth = float(rip_depth)  # 
        self.rip_position = self.flange_length/2 - self.rip_width/2 - 1.0  # 

    def feature_local(self):  # 
        p1 = gp_Pnt(self.rip_position, self.flange_width, 0.)
        p2 = gp_Pnt(self.rip_position, self.flange_width - self.rip_depth, 0.)
        p3 = gp_Pnt(self.rip_position + self.rip_width, self.flange_width - self.rip_depth, 0.)
        p4 = gp_Pnt(self.rip_position + self.rip_width, self.flange_width, 0.)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p3).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        rip = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        return rip.Shape()


class CommonHole(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height, bend4_width,
                 hole_spacing, small_hole_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.bend4_width = float(bend4_width)  # 
        self.hole_spacing = float(hole_spacing)  # 
        self.small_hole_radius = float(small_hole_radius)  # 

    def feature_local(self):  # 
        f_p1 = self.flange_length/2 - self.bend4_width/2 + self.hole_spacing
        f_p2 = self.flange_length/2 + self.bend4_width/2 - self.hole_spacing
        z = self.flange_thickness - self.bend4_radius
        c1 = gp_Pnt(f_p1, 0., z - self.bend4_height + self.hole_spacing)
        c2 = gp_Pnt(f_p1, 0., z - self.hole_spacing)
        c3 = gp_Pnt(f_p2, 0., z - self.bend4_height + self.hole_spacing)
        c4 = gp_Pnt(f_p2, 0., z - self.hole_spacing)
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.small_hole_radius)
        circle2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 1., 0.)), self.small_hole_radius)
        circle3 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 1., 0.)), self.small_hole_radius)
        circle4 = gp_Circ(gp_Ax2(c4, gp_Dir(0., 1., 0.)), self.small_hole_radius)  # 
        circle_w1 = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle1).Value()).Edge())
        circle_w2 = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle2).Value()).Edge())
        circle_w3 = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle3).Value()).Edge())
        circle_w4 = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle4).Value()).Edge())
        n1 = gp_Vec(0., self.flange_thickness, 0.)  # 
        common_hole1 = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(circle_w1.Wire()).Face(), n1).Shape()  # 
        common_hole2 = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(circle_w2.Wire()).Face(), n1).Shape()  # 
        common_hole3 = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(circle_w3.Wire()).Face(), n1).Shape()  # 
        common_hole4 = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(circle_w4.Wire()).Face(), n1).Shape()  # 
        common_hole = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(common_hole1, common_hole2).Shape(),
                                       BRepAlgoAPI_Fuse(common_hole3, common_hole4).Shape())  # 

        return common_hole.Shape()


class CommonGroove(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, groove_spacing, groove_angle, groove_length,
                 groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.groove_spacing = float(groove_spacing)  # 
        self.groove_angle = float(radians(groove_angle))  # 
        self.groove_length = float(groove_length)  # 
        self.groove_width = float(groove_width)  # 

    def feature_local(self):  # 
        delta_y_1 = self.groove_length/2 * cos(self.groove_angle)
        delta_y_2 = self.groove_width/2 * sin(self.groove_angle)
        delta_x_1 = self.groove_length/2 * sin(self.groove_angle)
        delta_x_2 = self.groove_width/2 * cos(self.groove_angle)
        y1 = self.flange_width/2 + self.groove_spacing
        y2 = self.flange_width / 2 - self.groove_spacing
        x1 = self.flange_length/2 + self.groove_spacing/2
        x2 = self.flange_length/2 - self.groove_spacing/2
        p1 = gp_Pnt(x1 + delta_x_1 + delta_x_2, y1 - delta_y_1 + delta_y_2, 0.)
        p2 = gp_Pnt(x1 + delta_x_1 - delta_x_2, y1 - delta_y_1 - delta_y_2, 0.)
        p3 = gp_Pnt(x1 - delta_x_1 + delta_x_2, y1 + delta_y_1 + delta_y_2, 0.)
        p4 = gp_Pnt(x1 - delta_x_1 - delta_x_2, y1 + delta_y_1 - delta_y_2, 0.)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()  # 
        c1 = gp_Pnt(x1 + delta_x_1, y1 - delta_y_1, 0.)
        c2 = gp_Pnt(x1 - delta_x_1, y1 + delta_y_1, 0.)  # 
        circle_1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.groove_width/2)
        circle_2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.groove_width/2)
        circle_are_1 = GC_MakeArcOfCircle(circle_1, self.groove_angle + radians(180), self.groove_angle, True)
        circle_arc_2 = GC_MakeArcOfCircle(circle_2, self.groove_angle, self.groove_angle + radians(180), True)  # 
        circle_e_1 = BRepBuilderAPI_MakeEdge(circle_are_1.Value()).Edge()
        circle_e_2 = BRepBuilderAPI_MakeEdge(circle_arc_2.Value()).Edge()  # 
        groove_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_1, e1, circle_e_2, e2).Wire())
        groove1 = BRepPrimAPI_MakePrism(groove_f1.Face(), gp_Vec(0., 0., self.flange_thickness))

        p5 = gp_Pnt(x1 + delta_x_1 + delta_x_2, y2 + delta_y_1 - delta_y_2, 0.)
        p6 = gp_Pnt(x1 + delta_x_1 - delta_x_2, y2 + delta_y_1 + delta_y_2, 0.)
        p7 = gp_Pnt(x1 - delta_x_1 + delta_x_2, y2 - delta_y_1 - delta_y_2, 0.)
        p8 = gp_Pnt(x1 - delta_x_1 - delta_x_2, y2 - delta_y_1 + delta_y_2, 0.)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()  # 
        c3 = gp_Pnt(x1 + delta_x_1, y2 + delta_y_1, 0.)
        c4 = gp_Pnt(x1 - delta_x_1, y2 - delta_y_1, 0.)  # 
        circle_3 = gp_Circ(gp_Ax2(c3, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_4 = gp_Circ(gp_Ax2(c4, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_3 = GC_MakeArcOfCircle(circle_3, -self.groove_angle, -self.groove_angle + radians(180), True)
        circle_arc_4 = GC_MakeArcOfCircle(circle_4, -self.groove_angle + radians(180), -self.groove_angle, True)
        circle_e_3 = BRepBuilderAPI_MakeEdge(circle_are_3.Value()).Edge()
        circle_e_4 = BRepBuilderAPI_MakeEdge(circle_arc_4.Value()).Edge()  # 
        groove_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_3, e3, circle_e_4, e4).Wire())
        groove2 = BRepPrimAPI_MakePrism(groove_f2.Face(), gp_Vec(0., 0., self.flange_thickness))

        p9 = gp_Pnt(x2 - delta_x_1 - delta_x_2, y1 - delta_y_1 + delta_y_2, 0.)
        p10 = gp_Pnt(x2 - delta_x_1 + delta_x_2, y1 - delta_y_1 - delta_y_2, 0.)
        p11 = gp_Pnt(x2 + delta_x_1 - delta_x_2, y1 + delta_y_1 + delta_y_2, 0.)
        p12 = gp_Pnt(x2 + delta_x_1 + delta_x_2, y1 + delta_y_1 - delta_y_2, 0.)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value()).Edge()  # 
        c5 = gp_Pnt(x2 - delta_x_1, y1 - delta_y_1, 0.)
        c6 = gp_Pnt(x2 + delta_x_1, y1 + delta_y_1, 0.)  # 
        circle_5 = gp_Circ(gp_Ax2(c5, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_6 = gp_Circ(gp_Ax2(c6, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_5 = GC_MakeArcOfCircle(circle_5, -self.groove_angle + radians(180), -self.groove_angle, True)
        circle_arc_6 = GC_MakeArcOfCircle(circle_6, -self.groove_angle, -self.groove_angle + radians(180), True)
        circle_e_5 = BRepBuilderAPI_MakeEdge(circle_are_5.Value()).Edge()
        circle_e_6 = BRepBuilderAPI_MakeEdge(circle_arc_6.Value()).Edge()  # 
        groove_f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_5, e5, circle_e_6, e6).Wire())
        groove3 = BRepPrimAPI_MakePrism(groove_f3.Face(), gp_Vec(0., 0., self.flange_thickness))

        p13 = gp_Pnt(x2 - delta_x_1 - delta_x_2, y2 + delta_y_1 - delta_y_2, 0.)
        p14 = gp_Pnt(x2 - delta_x_1 + delta_x_2, y2 + delta_y_1 + delta_y_2, 0.)
        p15 = gp_Pnt(x2 + delta_x_1 - delta_x_2, y2 - delta_y_1 - delta_y_2, 0.)
        p16 = gp_Pnt(x2 + delta_x_1 + delta_x_2, y2 - delta_y_1 + delta_y_2, 0.)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p15).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p16).Value()).Edge()  # 
        c7 = gp_Pnt(x2 - delta_x_1, y2 + delta_y_1, 0.)
        c8 = gp_Pnt(x2 + delta_x_1, y2 - delta_y_1, 0.)  # 
        circle_7 = gp_Circ(gp_Ax2(c7, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_8 = gp_Circ(gp_Ax2(c8, gp_Dir(0., 0., 1.)), self.groove_width / 2)
        circle_are_7 = GC_MakeArcOfCircle(circle_7, self.groove_angle, self.groove_angle + radians(180), True)
        circle_arc_8 = GC_MakeArcOfCircle(circle_8, self.groove_angle + radians(180), self.groove_angle, True)  # 
        circle_e_7 = BRepBuilderAPI_MakeEdge(circle_are_7.Value()).Edge()
        circle_e_8 = BRepBuilderAPI_MakeEdge(circle_arc_8.Value()).Edge()  # 
        groove_f4 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_e_7, e7, circle_e_8, e8).Wire())
        groove4 = BRepPrimAPI_MakePrism(groove_f4.Face(), gp_Vec(0., 0., self.flange_thickness))
        groove = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(groove1.Shape(), groove2.Shape()).Shape(),
                                  BRepAlgoAPI_Fuse(groove3.Shape(), groove4.Shape()).Shape())

        return groove.Shape()


class Vent(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, vent_x_position, vent_y_position, vent_spacing,
                 first_radius, hole_width=()):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.vent_x_position = float(vent_x_position)  # x
        self.vent_y_position = float(vent_y_position)  # y
        self.vent_spacing = float(vent_spacing)  # 
        self.first_radius = float(first_radius)  # 
        self.hole_width = hole_width  # 

    def feature_local(self):
        # 
        c = gp_Pnt(self.vent_x_position - self.vent_spacing/2, self.vent_y_position + self.vent_spacing/2, 0.)  # 
        axis = gp_Dir(0., 0., 1.)
        circle_axis = gp_Ax2(c, axis)  # 
        circle = gp_Circ(circle_axis, self.first_radius)
        circle_arc = GC_MakeArcOfCircle(circle, radians(90), radians(180), True)
        p1 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - self.first_radius,
                    self.vent_y_position + self.vent_spacing/2, 0.)
        p2 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                    self.vent_y_position + self.vent_spacing/2 + self.first_radius, 0.)
        circle_arc_e = BRepBuilderAPI_MakeEdge(circle_arc.Value())
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c, p1).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c, p2).Value())
        w1 = BRepBuilderAPI_MakeWire(circle_arc_e.Edge(), e1.Edge(), e2.Edge())
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())
        n1 = gp_Vec(0., 0., self.flange_thickness)
        vent = BRepPrimAPI_MakePrism(f1.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle1 = gp_Circ(circle_axis, vent_radius)
            circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(180), True)
            p3 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - vent_radius,
                        self.vent_y_position + self.vent_spacing/2, 0.)
            p4 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                        self.vent_y_position + self.vent_spacing/2 + vent_radius, 0.)
            vent_radius += i
            circle2 = gp_Circ(circle_axis, vent_radius)
            circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(180), True)
            p5 = gp_Pnt(self.vent_x_position - self.vent_spacing/2 - vent_radius,
                        self.vent_y_position + self.vent_spacing/2, 0.)
            p6 = gp_Pnt(self.vent_x_position - self.vent_spacing/2,
                        self.vent_y_position + self.vent_spacing/2 + vent_radius, 0.)
            circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
            circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
            e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value())
            e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p6).Value())
            w2 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e3.Edge(), e4.Edge())
            w2.Add(circle_arc_e2.Edge())
            f2 = BRepBuilderAPI_MakeFace(w2.Wire())
            hole = BRepPrimAPI_MakePrism(f2.Face(), n1)
            vent = BRepAlgoAPI_Fuse(vent.Shape(), hole.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # 
        c1 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2, self.vent_y_position + self.vent_spacing / 2,
                    0.)  # 
        circle_axis_1 = gp_Ax2(c1, axis)  # 
        circle_3 = gp_Circ(circle_axis_1, self.first_radius)
        circle_arc_3 = GC_MakeArcOfCircle(circle_3, radians(0), radians(90), True)
        p7 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + self.first_radius,
                    self.vent_y_position + self.vent_spacing / 2, 0.)
        p8 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                    self.vent_y_position + self.vent_spacing / 2 + self.first_radius, 0.)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc_3.Value())
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c1, p7).Value())
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c1, p8).Value())
        w3 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e5.Edge(), e6.Edge())
        f3 = BRepBuilderAPI_MakeFace(w3.Wire())
        vent1 = BRepPrimAPI_MakePrism(f3.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle4 = gp_Circ(circle_axis_1, vent_radius)
            circle_arc4 = GC_MakeArcOfCircle(circle4, radians(0), radians(90), True)
            p9 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                        self.vent_y_position + self.vent_spacing / 2, 0.)
            p10 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position + self.vent_spacing / 2 + vent_radius, 0.)
            vent_radius += i
            circle5 = gp_Circ(circle_axis_1, vent_radius)
            circle_arc5 = GC_MakeArcOfCircle(circle5, radians(0), radians(90), True)
            p11 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position + self.vent_spacing / 2, 0.)
            p12 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position + self.vent_spacing / 2 + vent_radius, 0.)
            circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())
            circle_arc_e5 = BRepBuilderAPI_MakeEdge(circle_arc5.Value())
            e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p11).Value())
            e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p12).Value())
            w4 = BRepBuilderAPI_MakeWire(circle_arc_e4.Edge(), e7.Edge(), e8.Edge())
            w4.Add(circle_arc_e5.Edge())
            f4 = BRepBuilderAPI_MakeFace(w4.Wire())
            hole1 = BRepPrimAPI_MakePrism(f4.Face(), n1)
            vent1 = BRepAlgoAPI_Fuse(vent1.Shape(), hole1.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # 
        c2 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2, self.vent_y_position - self.vent_spacing / 2,
                    0.)  # 
        circle_axis_2 = gp_Ax2(c2, axis)  # 
        circle_6 = gp_Circ(circle_axis_2, self.first_radius)
        circle_arc_6 = GC_MakeArcOfCircle(circle_6, -radians(90), radians(0), True)
        p13 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + self.first_radius,
                     self.vent_y_position - self.vent_spacing / 2, 0.)
        p14 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                     self.vent_y_position - self.vent_spacing / 2 - self.first_radius, 0.)
        circle_arc_e6 = BRepBuilderAPI_MakeEdge(circle_arc_6.Value())
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c2, p13).Value())
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c2, p14).Value())
        w5 = BRepBuilderAPI_MakeWire(circle_arc_e6.Edge(), e9.Edge(), e10.Edge())
        f5 = BRepBuilderAPI_MakeFace(w5.Wire())
        vent2 = BRepPrimAPI_MakePrism(f5.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle7 = gp_Circ(circle_axis_2, vent_radius)
            circle_arc7 = GC_MakeArcOfCircle(circle7, -radians(90), radians(0), True)
            p15 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p16 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            vent_radius += i
            circle8 = gp_Circ(circle_axis_2, vent_radius)
            circle_arc8 = GC_MakeArcOfCircle(circle8, -radians(90), radians(0), True)
            p17 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2 + vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p18 = gp_Pnt(self.vent_x_position + self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            circle_arc_e7 = BRepBuilderAPI_MakeEdge(circle_arc7.Value())
            circle_arc_e8 = BRepBuilderAPI_MakeEdge(circle_arc8.Value())
            e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p15, p17).Value())
            e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p16, p18).Value())
            w6 = BRepBuilderAPI_MakeWire(circle_arc_e7.Edge(), e11.Edge(), e12.Edge())
            w6.Add(circle_arc_e8.Edge())
            f6 = BRepBuilderAPI_MakeFace(w6.Wire())
            hole2 = BRepPrimAPI_MakePrism(f6.Face(), n1)
            vent2 = BRepAlgoAPI_Fuse(vent2.Shape(), hole2.Shape())
            vent_radius = vent_radius + self.vent_spacing

        # 
        c3 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2, self.vent_y_position - self.vent_spacing / 2,
                    0.)  # 
        circle_axis_3 = gp_Ax2(c3, axis)  # 
        circle_9 = gp_Circ(circle_axis_3, self.first_radius)
        circle_arc_9 = GC_MakeArcOfCircle(circle_9, -radians(180), -radians(90), True)
        p19 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - self.first_radius,
                     self.vent_y_position - self.vent_spacing / 2, 0.)
        p20 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                     self.vent_y_position - self.vent_spacing / 2 - self.first_radius, 0.)
        circle_arc_e9 = BRepBuilderAPI_MakeEdge(circle_arc_9.Value())
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c3, p19).Value())
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(c3, p20).Value())
        w7 = BRepBuilderAPI_MakeWire(circle_arc_e9.Edge(), e13.Edge(), e14.Edge())
        f7 = BRepBuilderAPI_MakeFace(w7.Wire())
        vent3 = BRepPrimAPI_MakePrism(f7.Face(), n1)
        vent_radius = self.first_radius + self.vent_spacing
        for i in self.hole_width:
            i = float(i)
            circle10 = gp_Circ(circle_axis_3, vent_radius)
            circle_arc10 = GC_MakeArcOfCircle(circle10, -radians(180), -radians(90), True)
            p21 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p22 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            vent_radius += i
            circle11 = gp_Circ(circle_axis_3, vent_radius)
            circle_arc11 = GC_MakeArcOfCircle(circle11, -radians(180), -radians(90), True)
            p23 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2 - vent_radius,
                         self.vent_y_position - self.vent_spacing / 2, 0.)
            p24 = gp_Pnt(self.vent_x_position - self.vent_spacing / 2,
                         self.vent_y_position - self.vent_spacing / 2 - vent_radius, 0.)
            circle_arc_e10 = BRepBuilderAPI_MakeEdge(circle_arc10.Value())
            circle_arc_e11 = BRepBuilderAPI_MakeEdge(circle_arc11.Value())
            e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p21, p23).Value())
            e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p22, p24).Value())
            w8 = BRepBuilderAPI_MakeWire(circle_arc_e10.Edge(), e15.Edge(), e16.Edge())
            w8.Add(circle_arc_e11.Edge())
            f8 = BRepBuilderAPI_MakeFace(w8.Wire())
            hole3 = BRepPrimAPI_MakePrism(f8.Face(), n1)
            vent3 = BRepAlgoAPI_Fuse(vent3.Shape(), hole3.Shape())
            vent_radius = vent_radius + self.vent_spacing

        vent4 = BRepAlgoAPI_Fuse(vent.Shape(), vent1.Shape())
        vent5 = BRepAlgoAPI_Fuse(vent2.Shape(), vent3.Shape())
        vent_feature = BRepAlgoAPI_Fuse(vent4.Shape(), vent5.Shape())

        return vent_feature.Shape()


class Array(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, array_length, array_width,
                 array_x_position, array_y_position, array_spacing, array_num=()):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.array_length = float(array_length)  # 
        self.array_width = float(array_width)  # 
        self.array_x_position = float(array_x_position)  # x
        self.array_y_position = float(array_y_position)  # y
        self.array_spacing = float(array_spacing)  # 
        self.array_num = array_num  # nm

    def feature_local(self):  # 
        p1 = gp_Pnt(self.array_x_position, self.array_y_position, 0.)
        p2 = gp_Pnt(self.array_x_position + self.array_length, self.array_y_position, 0.)
        p3 = gp_Pnt(self.array_x_position, self.array_y_position + self.array_width, 0.)
        p4 = gp_Pnt(self.array_x_position + self.array_length,
                    self.array_y_position + self.array_width, 0.)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p4).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, e4)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        array = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        for j in range(0, self.array_num[1], 1):
            j = float(j)
            y = self.array_width * j + self.array_spacing * j
            for i in range(0, self.array_num[0], 1):
                i = float(i)
                x = self.array_length * i + self.array_spacing * i
                p5 = gp_Pnt(self.array_x_position + x, self.array_y_position + y, 0.)
                p6 = gp_Pnt(self.array_x_position + self.array_length + x, self.array_y_position + y, 0.)
                p7 = gp_Pnt(self.array_x_position + x, self.array_y_position + self.array_width + y, 0.)
                p8 = gp_Pnt(self.array_x_position + self.array_length + x,
                            self.array_y_position + self.array_width + y, 0.)  # 
                e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
                e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p7).Value()).Edge()
                e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
                e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()  # 
                w2 = BRepBuilderAPI_MakeWire(e5, e6, e7, e8)  # 
                f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
                rip_flange = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

                array = BRepAlgoAPI_Fuse(array.Shape(), rip_flange.Shape())  # 

        return array.Shape()


class ProfiledGroove(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend5_radius,
                 bend5_width, groove_position, groove_w_in_bend, groove_l_in_bend, groove_l_in_flange, groove_num):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend_radius = float(bend_radius)  # 
        self.bend_height = float(bend_height)  # 
        self.bend5_angle = float(radians(70))  # 
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_width = float(bend5_width)  # 
        self.groove_position = float(groove_position)  # 
        self.groove_w_in_bend = float(groove_w_in_bend)  # 
        self.groove_l_in_bend = float(groove_l_in_bend)  # 
        self.groove_l_in_flange = float(groove_l_in_flange)  # 
        self.groove_num = int(groove_num)  # 

    def single_flange(self, position):
        z = self.bend_radius + self.bend_height - self.bend5_radius
        inter_radius = self.bend5_radius - self.flange_thickness
        c1 = gp_Pnt(self.bend5_radius - self.bend_radius, position, z)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = -self.bend_radius + self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        x2 = -self.bend_radius + self.bend5_radius - inter_radius * cos(self.bend5_angle)  # x
        z1 = z + self.bend5_radius * sin(self.bend5_angle)
        z2 = z + inter_radius * sin(self.bend5_angle)  # z
        p1 = gp_Pnt(-self.bend_radius, position, z)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, position, z)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), gp_Pnt(x2, position, z2)).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.groove_w_in_bend, 0.))  # 

        c2 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position + self.groove_w_in_bend/2,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        axis_1 = gp_Dir(cos(self.bend5_angle), 0., -sin(self.bend5_angle))
        circle3 = gp_Circ(gp_Ax2(c2, axis_1), self.groove_w_in_bend / 2)
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90), -radians(90), True)
        p3 = gp_Pnt(x1, position + self.groove_w_in_bend, z1)
        p4 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        p5 = gp_Pnt(x1 + self.groove_l_in_bend * sin(self.bend5_angle), position + self.groove_w_in_bend,
                    z1 + self.groove_l_in_bend * cos(self.bend5_angle))
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, position, z1), p4).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value()).Edge()
        groove1_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e3, e4, e5, circle_arc_e3).Wire())
        n1 = gp_Vec(self.flange_thickness * cos(self.bend5_angle), 0., -self.flange_thickness * sin(self.bend5_angle))
        groove1 = BRepPrimAPI_MakePrism(groove1_f.Face(), n1)  # 

        c3 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend/2, z - self.groove_l_in_flange)
        circle4 = gp_Circ(gp_Ax2(c3, gp_Dir(1., 0., 0.)), self.groove_w_in_bend / 2)  # 
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90), -radians(90), True)  # 
        p6 = gp_Pnt(-self.bend_radius, position, z - self.groove_l_in_flange)
        p7 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend, z)
        p8 = gp_Pnt(-self.bend_radius, position + self.groove_w_in_bend, z - self.groove_l_in_flange)
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(-self.bend_radius, position, z), p6).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(-self.bend_radius, position, z), p7).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        groove2_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(circle_arc_e4, e6, e7, e8).Wire())
        groove2 = BRepPrimAPI_MakePrism(groove2_f.Face(), gp_Vec(self.flange_thickness, 0., 0.))
        groove = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(bend_arc.Shape(), groove1.Shape()).Shape(), groove2.Shape())

        return groove

    def feature_local(self):
        cut_feature = self.single_flange(self.groove_position)
        p = self.groove_position
        for i in range(self.groove_num):
            p_increment = p + (self.groove_w_in_bend + 2.0) * i
            single = self.single_flange(p_increment)
            cut_feature = BRepAlgoAPI_Fuse(cut_feature.Shape(), single.Shape())

        return cut_feature.Shape()

    def bend_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        y1 = self.flange_width / 2 - self.bend5_width / 2
        z1 = self.bend_radius + self.bend_height - self.bend5_radius
        c1 = gp_Pnt(self.bend5_radius - self.bend_radius, y1, z1)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(270), radians(270) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        dx1 = self.bend5_radius - self.bend5_radius * cos(self.bend5_angle)
        dx2 = self.bend5_radius - inter_radius * cos(self.bend5_angle)  # y
        dz1 = self.bend5_radius * sin(self.bend5_angle)
        dz2 = inter_radius * sin(self.bend5_angle)  # z
        p1 = gp_Pnt(dx1 - self.bend_radius, y1, z1 + dz1)
        p2 = gp_Pnt(dx2 - self.bend_radius, y1, z1 + dz2)
        p3 = gp_Pnt(-self.bend_radius, y1, z1)
        p4 = gp_Pnt(self.flange_thickness - self.bend_radius, y1, z1)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value())  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.bend5_width, 0.))  # 
        bend_arc = BRepAlgoAPI_Cut(arc.Shape(), self.feature_local())

        return bend_arc.Shape()


class ProfiledArray(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, array_position,
                 array_w_in_bend, array_l_in_bend, array_l_in_flange, array_num):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend_radius = float(bend_radius)  # 
        self.bend_height = float(bend_height)  # 
        self.array_position = float(array_position)  # 
        self.array_w_in_bend = float(array_w_in_bend)  # 
        self.array_l_in_bend = float(array_l_in_bend)  # 
        self.array_l_in_flange = float(array_l_in_flange)  # 
        self.array_num = int(array_num)  # 

    def single_flange(self, position):
        inter_radius = self.bend_radius - self.flange_thickness
        circle1 = gp_Circ(gp_Ax2(gp_Pnt(0., position, self.bend_radius), gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(gp_Pnt(0., position, self.bend_radius), gp_Dir(0., 1., 0.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # 
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, position, self.bend_radius)
        p2 = gp_Pnt(-inter_radius, position, self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.),
                                                    gp_Pnt(0., position, self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        bend_arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.array_w_in_bend, 0.))  # 

        p3 = gp_Pnt(-self.bend_radius, position + self.array_w_in_bend, self.bend_radius)
        p4 = gp_Pnt(-self.bend_radius, position, self.bend_radius + self.array_l_in_bend)
        p5 = gp_Pnt(-self.bend_radius, position + self.array_w_in_bend, self.bend_radius + self.array_l_in_bend)
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p5).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        array1_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e3, e4, e5, e6).Wire())  # 
        array1 = BRepPrimAPI_MakePrism(array1_f.Face(), gp_Vec(self.flange_thickness, 0., 0.))  # 

        p6 = gp_Pnt(0., position + self.array_w_in_bend, 0.)
        p7 = gp_Pnt(self.array_l_in_flange, position, 0.)
        p8 = gp_Pnt(self.array_l_in_flange, position + self.array_w_in_bend, 0.)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.), p6).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., position, 0.), p7).Value()).Edge()
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p8).Value()).Edge()
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p8).Value()).Edge()
        array2_f = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e7, e8, e9, e10).Wire())
        array2 = BRepPrimAPI_MakePrism(array2_f.Face(), gp_Vec(0., 0., self.flange_thickness))
        array = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(bend_arc.Shape(), array1.Shape()).Shape(), array2.Shape())

        return array

    def feature_local(self):
        cut_feature = self.single_flange(self.array_position)
        p = self.array_position
        for i in range(self.array_num):
            p_increment = p + (self.array_w_in_bend + 5.0) * i
            single = self.single_flange(p_increment)
            cut_feature = BRepAlgoAPI_Fuse(cut_feature.Shape(), single.Shape())

        return cut_feature.Shape()

    def bend_part(self):
        c1 = gp_Pnt(0., 0., self.bend_radius)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 1., 0.)), self.bend_radius - self.flange_thickness)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(270), True)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(270), True)  # 
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        p1 = gp_Pnt(-self.bend_radius, 0., self.bend_radius)
        p2 = gp_Pnt(self.flange_thickness - self.bend_radius, 0., self.bend_radius)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(0., 0., 0.), gp_Pnt(0., 0., self.flange_thickness)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., self.flange_width, 0.))  # 
        bend_arc = BRepAlgoAPI_Cut(arc.Shape(), self.feature_local())

        return bend_arc.Shape()


class Bend(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend4_radius, bend4_height, bend4_width,
                 bend5_radius, bend5_angle, bend5_length):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend4_radius = float(bend4_radius)  # 
        self.bend4_height = float(bend4_height)  # 
        self.bend4_width = float(bend4_width)  # 
        self.bend5_radius = float(bend5_radius)  # 
        self.bend5_angle = float(radians(bend5_angle))  # )
        self.bend5_length = float(bend5_length)  # 

    def bend_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        x = self.flange_length / 2 - self.bend4_width / 2
        y = self.flange_thickness
        z = self.flange_thickness - self.bend4_radius
        c1 = gp_Pnt(x, y - self.bend5_radius, z)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.bend5_radius)  # 
        circle2 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(90), radians(90) + self.bend5_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(90), radians(90) + self.bend5_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value()).Edge()  # 
        x1 = x - self.bend5_radius * sin(self.bend5_angle)
        x2 = x - inter_radius * sin(self.bend5_angle)  # x
        y1 = y - self.bend5_radius + self.bend5_radius * cos(self.bend5_angle)
        y2 = y - self.bend5_radius + inter_radius * cos(self.bend5_angle)  # y
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, y, z), gp_Pnt(x, 0., z)).Value()).Edge()  # 
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1, e1, circle_arc_e2, e2)
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        arc1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., -self.bend4_height))  # 

        c2 = gp_Pnt(x + self.bend4_width, y - self.bend5_radius, z)  # 
        circle3 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.bend5_radius)  # 
        circle4 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(90) - self.bend5_angle, radians(90), True)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(90) - self.bend5_angle, radians(90), True)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value()).Edge()  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value()).Edge()  # 
        x3 = x + self.bend4_width + self.bend5_radius * sin(self.bend5_angle)
        x4 = x + self.bend4_width + inter_radius * sin(self.bend5_angle)  # z
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), gp_Pnt(x4, y2, z)).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x + self.bend4_width, y, z),
                                                    gp_Pnt(x + self.bend4_width, 0., z)).Value()).Edge()
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3, e3, circle_arc_e4, e4)
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        arc2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., 0., -self.bend4_height))  # 
        bend_arc = BRepAlgoAPI_Fuse(arc1.Shape(), arc2.Shape())

        return bend_arc.Shape()

    def flange_part(self):
        inter_radius = self.bend5_radius - self.flange_thickness
        x = self.flange_length / 2 - self.bend4_width / 2
        z = self.flange_thickness - self.bend4_radius
        x1 = x - self.bend5_radius * sin(self.bend5_angle)
        x2 = x - inter_radius * sin(self.bend5_angle)  # x
        y1 = self.flange_thickness - self.bend5_radius + self.bend5_radius * cos(self.bend5_angle)
        y2 = self.flange_thickness - self.bend5_radius + inter_radius * cos(self.bend5_angle)  # y
        p1 = gp_Pnt(x1, y1, z - self.bend4_height)
        p2 = gp_Pnt(x2, y2, z - self.bend4_height)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), p1).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x2, y2, z), p2).Value()).Edge()
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        edge_flange_f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire())  # 
        n1 = gp_Vec(-self.bend5_length * cos(self.bend5_angle), -self.bend5_length * sin(self.bend5_angle), 0.)
        flange1 = BRepPrimAPI_MakePrism(edge_flange_f1.Face(), n1)  # 

        x3 = x + self.bend4_width + self.bend5_radius * sin(self.bend5_angle)
        x4 = x + self.bend4_width + inter_radius * sin(self.bend5_angle)  # z
        p3 = gp_Pnt(x3, y1, z - self.bend4_height)
        p4 = gp_Pnt(x4, y2, z - self.bend4_height)
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), gp_Pnt(x4, y2, z)).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y1, z), p3).Value()).Edge()
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x4, y2, z), p4).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p4).Value()).Edge()
        edge_flange_f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e5, e6, e7, e8).Wire())  # 
        n2 = gp_Vec(self.bend5_length * cos(self.bend5_angle), -self.bend5_length * sin(self.bend5_angle), 0.)
        flange2 = BRepPrimAPI_MakePrism(edge_flange_f2.Face(), n2)  # 
        bend_flange = BRepAlgoAPI_Fuse(flange1.Shape(), flange2.Shape())  # 

        return bend_flange.Shape()

    def feature_local(self):
        bend = BRepAlgoAPI_Fuse(self.bend_part(), self.flange_part())

        return bend.Shape()


class Roll (object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, bend1_radius, bend1_height, bend2_radius,
                 bend2_length, bend3_radius, bend3_height, bend3_width, roll_angle, roll_radius, groove_length,
                 groove_width):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.bend1_radius = float(bend1_radius)  # 
        self.bend1_height = float(bend1_height)  # 
        self.bend2_radius = float(bend2_radius)  # 
        self.bend2_length = float(bend2_length)  # 
        self.bend3_radius = float(bend3_radius)  # 
        self.bend3_height = float(bend3_height)  # 
        self.bend3_width = float(bend3_width)  # 
        self.roll_angle = float(radians(roll_angle))  # 
        self.roll_radius = float(roll_radius)  # 
        self.groove_length = float(groove_length)  # 
        self.groove_width = float(groove_width)  # 

    def roll_part(self):  # 
        x = self.flange_length + self.bend1_radius + self.bend2_radius - 2 * self.flange_thickness + self.bend2_length
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        inter_radius = self.roll_radius - self.flange_thickness
        circle1 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, y, z), gp_Dir(0., 0., 1.)), self.roll_radius)  # 
        circle2 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, y, z), gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(180), radians(180) + self.roll_angle, True)
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(180), radians(180) + self.roll_angle, True)
        circle_arc_e1 = BRepBuilderAPI_MakeEdge(circle_arc1.Value())  # 
        circle_arc_e2 = BRepBuilderAPI_MakeEdge(circle_arc2.Value())  # 
        x1 = x + self.roll_radius - self.roll_radius * cos(self.roll_angle)
        x2 = x + self.roll_radius - inter_radius * cos(self.roll_angle)  # x
        y1 = y - self.roll_radius * sin(self.roll_angle)
        y2 = y - inter_radius * sin(self.roll_angle)  # z
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x1, y1, z), gp_Pnt(x2, y2, z)).Value())
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, y, z), gp_Pnt(x + self.flange_thickness, y, z)).Value())
        circle_arc_w1 = BRepBuilderAPI_MakeWire(circle_arc_e1.Edge(), e1.Edge(), circle_arc_e2.Edge(), e2.Edge())
        circle_arc_f1 = BRepBuilderAPI_MakeFace(circle_arc_w1.Wire())  # 
        roll1 = BRepPrimAPI_MakePrism(circle_arc_f1.Face(), gp_Vec(0., 0., self.bend3_height))  # 

        p = y + self.bend3_width
        circle3 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, p, z), gp_Dir(0., 0., 1.)), self.roll_radius)  # 
        circle4 = gp_Circ(gp_Ax2(gp_Pnt(x + self.roll_radius, p, z), gp_Dir(0., 0., 1.)), inter_radius)  # 
        circle_arc3 = GC_MakeArcOfCircle(circle3, radians(180) - self.roll_angle, radians(180), True)
        circle_arc4 = GC_MakeArcOfCircle(circle4, radians(180) - self.roll_angle, radians(180), True)
        circle_arc_e3 = BRepBuilderAPI_MakeEdge(circle_arc3.Value())  # 
        circle_arc_e4 = BRepBuilderAPI_MakeEdge(circle_arc4.Value())  # 
        x3 = x + self.roll_radius - self.roll_radius * cos(self.roll_angle)
        x4 = x + self.roll_radius - inter_radius * cos(self.roll_angle)  # x
        y3 = p + self.roll_radius * sin(self.roll_angle)
        y4 = p + inter_radius * sin(self.roll_angle)  # z
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x3, y3, z), gp_Pnt(x4, y4, z)).Value())
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(gp_Pnt(x, p, z), gp_Pnt(x + self.flange_thickness, p, z)).Value())
        circle_arc_w2 = BRepBuilderAPI_MakeWire(circle_arc_e3.Edge(), e3.Edge(), circle_arc_e4.Edge(), e4.Edge())
        circle_arc_f2 = BRepBuilderAPI_MakeFace(circle_arc_w2.Wire())  # 
        roll2 = BRepPrimAPI_MakePrism(circle_arc_f2.Face(), gp_Vec(0., 0., self.bend3_height))  # 
        roll = BRepAlgoAPI_Fuse(roll1.Shape(), roll2.Shape())

        return roll.Shape()

    def groove_part(self):  # 
        x = self.flange_length + self.bend1_radius + self.bend2_radius - 2 * self.flange_thickness + self.bend2_length
        x = x + self.roll_radius
        y = self.flange_width / 2 - self.bend3_width / 2
        z = self.bend1_radius + self.bend1_height + self.bend2_radius - self.flange_thickness + self.bend3_radius
        z = z + self.bend3_height / 2
        p1 = gp_Pnt(x, y, z - self.groove_length / 2)
        p2 = gp_Pnt(x, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        p3 = gp_Pnt(x - self.groove_width / 2, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p1).Value()).Edge()
        f1 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e1, e2, e3).Wire())
        cone1 = BRepPrimAPI_MakeRevol(f1.Face(), gp_Ax1(p2, gp_Dir(0., 1., 0.)))
        p4 = gp_Pnt(x, y, z + self.groove_length / 2)
        p5 = gp_Pnt(x, y - self.roll_radius - 1.0, z + self.groove_length / 2)
        p6 = gp_Pnt(x - self.groove_width / 2, y - self.roll_radius - 1.0, z + self.groove_length / 2)
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p4, p5).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p4).Value()).Edge()
        f2 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e4, e5, e6).Wire())
        cone2 = BRepPrimAPI_MakeRevol(f2.Face(), gp_Ax1(p5, gp_Dir(0., 1., 0.)))
        p7 = gp_Pnt(x + self.groove_width / 2, y - self.roll_radius - 1.0, z - self.groove_length / 2)
        e7 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p3).Value()).Edge()
        e8 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p3, p7).Value()).Edge()
        e9 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p7, p1).Value()).Edge()
        f3 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e7, e8, e9).Wire())
        column1 = BRepPrimAPI_MakePrism(f3.Face(), gp_Vec(0., 0., self.groove_length))

        p = y + self.bend3_width
        p8 = gp_Pnt(x, p, z - self.groove_length / 2)
        p9 = gp_Pnt(x, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        p10 = gp_Pnt(x - self.groove_width / 2, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        e10 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p9).Value()).Edge()
        e11 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p9, p10).Value()).Edge()
        e12 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p8).Value()).Edge()
        f4 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e10, e11, e12).Wire())
        cone3 = BRepPrimAPI_MakeRevol(f4.Face(), gp_Ax1(p9, gp_Dir(0., -1., 0.)))
        p11 = gp_Pnt(x, p, z + self.groove_length / 2)
        p12 = gp_Pnt(x, p + self.roll_radius + 1.0, z + self.groove_length / 2)
        p13 = gp_Pnt(x - self.groove_width / 2, p + self.roll_radius + 1.0, z + self.groove_length / 2)
        e13 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p11, p12).Value()).Edge()
        e14 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p12, p13).Value()).Edge()
        e15 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p13, p11).Value()).Edge()
        f5 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e13, e14, e15).Wire())
        cone4 = BRepPrimAPI_MakeRevol(f5.Face(), gp_Ax1(p5, gp_Dir(0., -1., 0.)))
        p14 = gp_Pnt(x + self.groove_width / 2, p + self.roll_radius + 1.0, z - self.groove_length / 2)
        e16 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p8, p10).Value()).Edge()
        e17 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p10, p14).Value()).Edge()
        e18 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p14, p8).Value()).Edge()
        f6 = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(e16, e17, e18).Wire())
        column2 = BRepPrimAPI_MakePrism(f6.Face(), gp_Vec(0., 0., self.groove_length))
        cut1 = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cone1.Shape(), cone2.Shape()).Shape(), column1.Shape())
        cut2 = BRepAlgoAPI_Fuse(BRepAlgoAPI_Fuse(cone3.Shape(), cone4.Shape()).Shape(), column2.Shape())
        groove = BRepAlgoAPI_Common(BRepAlgoAPI_Fuse(cut1.Shape(), cut2.Shape()).Shape(), self.roll_part())

        return groove.Shape()

    def feature_local(self):  # 
        feature_local = BRepAlgoAPI_Cut(self.roll_part(), self.groove_part())

        return feature_local.Shape()


class EarPlate(object):  # 
    def __init__(self, flange_length, flange_width, flange_thickness, ear_length, ear_width, ear_position, ear_radius):

        self.flange_length = float(flange_length)  # 
        self.flange_width = float(flange_width)  # 
        self.flange_thickness = float(flange_thickness)  # 
        self.ear_length = float(ear_length)  # 
        self.ear_width = float(ear_width)  # 
        self.ear_position = float(ear_position)  # 
        self.ear_radius = float(ear_radius)  # 

    def hole_part(self):
        external_radius = self.ear_width / 2  # 
        c1 = gp_Pnt(self.ear_position + external_radius, self.flange_width + self.ear_length, 0.)  # 
        circle_arc1 = GC_MakeCircle(gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), self.ear_radius))
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value())
        circle_arc1_w = BRepBuilderAPI_MakeWire(circle_arc1_e.Edge())
        circle_arc1_f = BRepBuilderAPI_MakeFace(circle_arc1_w.Wire())
        hole1 = BRepPrimAPI_MakePrism(circle_arc1_f.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        c2 = gp_Pnt(self.flange_length - self.ear_position - external_radius, self.flange_width + self.ear_length, 0.)
        circle_arc2 = GC_MakeCircle(gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), self.ear_radius))
        circle_arc2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value())
        circle_arc2_w = BRepBuilderAPI_MakeWire(circle_arc2_e.Edge())
        circle_arc2_f = BRepBuilderAPI_MakeFace(circle_arc2_w.Wire())
        hole2 = BRepPrimAPI_MakePrism(circle_arc2_f.Face(), gp_Vec(0., 0., self.flange_thickness))  # 
        ear_hole = BRepAlgoAPI_Fuse(hole1.Shape(), hole2.Shape())

        return ear_hole.Shape()

    def feature_local(self):  # 
        external_radius = self.ear_width / 2  # 
        p1 = gp_Pnt(self.ear_position, self.flange_width, 0.)
        p2 = gp_Pnt(self.ear_position + self.ear_width, self.flange_width, 0.)
        p3 = gp_Pnt(self.ear_position + self.ear_width, self.flange_width + self.ear_length, 0.)
        p4 = gp_Pnt(self.ear_position, self.flange_width + self.ear_length, 0.)  # 
        c1 = gp_Pnt(self.ear_position + external_radius, self.flange_width + self.ear_length, 0.)  # 
        circle1 = gp_Circ(gp_Ax2(c1, gp_Dir(0., 0., 1.)), external_radius)  # 
        circle_arc1 = GC_MakeArcOfCircle(circle1, radians(0), radians(180), True)  # 
        e1 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p2).Value()).Edge()
        e2 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p2, p3).Value()).Edge()
        e3 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p1, p4).Value()).Edge()
        circle_arc1_e = BRepBuilderAPI_MakeEdge(circle_arc1.Value()).Edge()  # 
        w1 = BRepBuilderAPI_MakeWire(e1, e2, e3, circle_arc1_e)  # 
        f1 = BRepBuilderAPI_MakeFace(w1.Wire())  # 
        ear_flange1 = BRepPrimAPI_MakePrism(f1.Face(), gp_Vec(0., 0., self.flange_thickness))  # 

        p5 = gp_Pnt(self.flange_length - self.ear_position, self.flange_width, 0.)
        p6 = gp_Pnt(self.flange_length - self.ear_position - self.ear_width, self.flange_width, 0.)
        p7 = gp_Pnt(self.flange_length - self.ear_position - self.ear_width, self.flange_width + self.ear_length, 0.)
        p8 = gp_Pnt(self.flange_length - self.ear_position, self.flange_width + self.ear_length, 0.)  # 
        c2 = gp_Pnt(self.flange_length - self.ear_position - external_radius, self.flange_width + self.ear_length, 0.)
        circle2 = gp_Circ(gp_Ax2(c2, gp_Dir(0., 0., 1.)), external_radius)  # 
        circle_arc2 = GC_MakeArcOfCircle(circle2, radians(0), radians(180), True)  # 
        e4 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p6).Value()).Edge()
        e5 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p6, p7).Value()).Edge()
        e6 = BRepBuilderAPI_MakeEdge(GC_MakeSegment(p5, p8).Value()).Edge()
        circle_arc2_e = BRepBuilderAPI_MakeEdge(circle_arc2.Value()).Edge()  # 
        w2 = BRepBuilderAPI_MakeWire(e4, e5, e6, circle_arc2_e)  # 
        f2 = BRepBuilderAPI_MakeFace(w2.Wire())  # 
        ear_flange2 = BRepPrimAPI_MakePrism(f2.Face(), gp_Vec(0., 0., self.flange_thickness))  # 
        ear_flange = BRepAlgoAPI_Fuse(ear_flange1.Shape(), ear_flange2.Shape())
        ear_plate = BRepAlgoAPI_Cut(ear_flange.Shape(), self.hole_part())  # 

        return ear_plate.Shape()

class feature_grouper(object):
    def __init__(self, flange_length, flange_width, flange_thickness, bend_radius, bend_height, bend1_radius,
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

    def group_features(self):  # 
        base_sheet = BaseSheet(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                               self.bend_height, self.bend1_radius, self.bend1_height, self.bend2_radius,
                               self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width, 7, 1.8,
                               self.bend4_radius, self.bend4_height, self.bend4_width, 6.3, 2, self.bend5_radius,
                               self.bend5_length, self.bend5_width, 5.2, 1.5)
        flang_hole1 = FlangHole(self.flange_length, self.flange_width, self.flange_thickness,
                                self.bend4_radius, self.bend4_height, 4, 5.5, 1)
        flang_hole2 = FlangHole(self.flange_length, self.flange_width, self.flange_thickness,
                                self.bend4_radius, self.bend4_height, 5, 4.5, 1.1)
        swelling1 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, 5, 6, 1.5)
        swelling2 = Swelling(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                             self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius,
                             self.bend3_height, self.bend3_width, 4, 5, 1.4)
        bend_groove1 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, 90, 3, 20, 28, 6, 1.5)
        bend_groove2 = BendGroove(self.flange_length, self.flange_width, self.flange_thickness, self.bend_radius,
                                  self.bend_height, 60, 4, 17, 30.5, 7, 1.4)
        rib1 = Rib(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius, self.bend1_height,
                   self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width,
                   7, 3)
        rib2 = Rib(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius, self.bend1_height,
                   self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height, self.bend3_width,
                   6, 4)
        rip1 = Rip(self.flange_length, self.flange_width, self.flange_thickness, 11.7, 8.4)
        rip2 = Rip(self.flange_length, self.flange_width, self.flange_thickness, 14.3, 6.2)
        common_hole1 = CommonHole(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius,
                                  self.bend4_height, self.bend4_width, 4, 2)
        common_hole2 = CommonHole(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius,
                                  self.bend4_height, self.bend4_width, 6, 2.5)
        common_groove1 = CommonGroove(self.flange_length, self.flange_width, self.flange_thickness, 27, 45, 9, 6)
        common_groove2 = CommonGroove(self.flange_length, self.flange_width, self.flange_thickness, 25, 60, 8, 5)
        vent1 = Vent(self.flange_length, self.flange_width, self.flange_thickness, 25, 45, 1.1, 2, (1, 1.5, 2))
        vent2 = Vent(self.flange_length, self.flange_width, self.flange_thickness, 20, 38, 0.8, 2.3, (0.8, 1, 1, 1.2))
        array1 = Array(self.flange_length, self.flange_width, self.flange_thickness, 7.6, 1.5, 38, 30, 1.2, (1, 10))
        array2 = Array(self.flange_length, self.flange_width, self.flange_thickness, 7, 1, 9.5, 60, 1, (4, 2))
        profiled_groove1 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          33, 4, 5, 4, 4)
        profiled_groove2 = ProfiledGroove(self.flange_length, self.flange_width, self.flange_thickness,
                                          self.bend_radius, self.bend_height, self.bend5_radius, self.bend5_width,
                                          39, 3, 6, 6, 3)
        profiled_array1 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height, 32, 2, 2.8, 2.5, 5)
        profiled_array2 = ProfiledArray(self.flange_length, self.flange_width, self.flange_thickness,
                                        self.bend_radius, self.bend_height, 27, 5.2, 1.6, 2.3, 4)
        bend1 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius, self.bend4_height,
                     self.bend4_width, 2, 60, 10)
        bend2 = Bend(self.flange_length, self.flange_width, self.flange_thickness, self.bend4_radius, self.bend4_height,
                     self.bend4_width, 1.5, 180, 11)
        roll1 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height,
                     self.bend3_width, 300, 7.5, 6, 4)
        roll2 = Roll(self.flange_length, self.flange_width, self.flange_thickness, self.bend1_radius,
                     self.bend1_height, self.bend2_radius, self.bend2_length, self.bend3_radius, self.bend3_height,
                     self.bend3_width, 270, 9, 6.5, 5)
        ear_plate1 = EarPlate(self.flange_length, self.flange_width, self.flange_thickness, 8, 6, 5, 2)
        ear_plate2 = EarPlate(self.flange_length, self.flange_width, self.flange_thickness, 10, 8, 4, 3)

        '''
        # Composite features
        compound = BRepAlgoAPI_Cut(base_sheet.feature_local(), flang_hole1.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), flang_hole1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), flang_hole2.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), flang_hole2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), swelling1.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), swelling1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), swelling2.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), swelling2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), bend_groove1.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), bend_groove1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), bend_groove2.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), bend_groove2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), rib1.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), rib1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), rib2.cut_flange())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), rib2.feature_local())

        # Subtractive features
        compound = BRepAlgoAPI_Cut(compound.Shape(), rip1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), rip2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), common_hole1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), common_hole2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), common_groove1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), common_groove2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), vent1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), vent2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), array1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), array2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), profiled_groove1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), profiled_groove2.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), profiled_array1.feature_local())
        compound = BRepAlgoAPI_Cut(compound.Shape(), profiled_array2.feature_local())

        # Additive features
        compound = BRepAlgoAPI_Fuse(compound.Shape(), bend1.feature_local())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), bend2.feature_local())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), roll1.feature_local())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), roll2.feature_local())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), ear_plate1.feature_local())
        compound = BRepAlgoAPI_Fuse(compound.Shape(), ear_plate2.feature_local())
        '''
        return\
            base_sheet, flang_hole1, flang_hole2, swelling1, swelling2, bend_groove1,\
            bend_groove2, rib1, rib2, rip1, rip2, common_hole1, common_hole2, common_groove1, common_groove2,\
            vent1, vent2, array1, array2, profiled_groove1, profiled_groove2, profiled_array1, profiled_array2,\
            bend1, bend2, roll1, roll2, ear_plate1, ear_plate2

# 
#new_compound = ProfiledArray(50, 90, 1, 3, 44, 20, 3, 3, 3, 5).feature_local()
# display, start_display, add_menu, add_function_to_menu = init_display()  #
#display.DisplayShape(new_compound, update=True)

#display.FitAll()
#start_display()

