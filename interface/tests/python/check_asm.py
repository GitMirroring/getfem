#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python GetFEM interface
#
# Copyright (C) 2018-2020 Yves Renard.
#
# This file is a part of GetFEM
#
# GetFEM  is  free software;  you  can  redistribute  it  and/or modify it
# under  the  terms  of the  GNU  Lesser General Public License as published
# by  the  Free Software Foundation;  either version 2.1 of the License,  or
# (at your option) any later version.
# This program  is  distributed  in  the  hope  that it will be useful,  but
# WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY
# or  FITNESS  FOR  A PARTICULAR PURPOSE.  See the GNU Lesser General Public
# License for more details.
# You  should  have received a copy of the GNU Lesser General Public License
# along  with  this program;  if not, write to the Free Software Foundation,
# Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301, USA.
#
############################################################################
"""  Test of the high generic assembly language.

  This program is used to check that Python-GetFEM interface, and more
  generally GetFEM are working. It focuses on testing some operations
  of the high generic assembly language.

  $Id$
"""
import numpy as np

import getfem as gf

NX = 4
m = gf.Mesh('triangles grid', np.arange(0,1+1./NX,1./NX),
                              np.arange(0,1+1./NX,1./NX))     # Structured mesh
fem = gf.Fem('FEM_PK(2,1)')
mfu = gf.MeshFem(m, 1); mfu.set_fem(fem)    # Lagrange P1 scalar fem
mfv = gf.MeshFem(m, 3); mfv.set_fem(fem)    # Lagrange P1 vector fem
mfw = gf.MeshFem(m, 2); mfw.set_fem(fem)    # Lagrange P1 vector fem
mim = gf.MeshIm(m, gf.Integ('IM_TRIANGLE(4)'))


U = mfu.eval('x+y')
V = mfv.eval('[x*y, x*y, x*y]')
W = mfw.eval('[x*y, x*y]')


md = gf.Model('real')

md.add_fem_variable('u', mfu)
md.set_variable('u', U)
md.add_fem_variable('v', mfv)
md.set_variable('v', V)
md.add_fem_variable('w', mfw)
md.set_variable('w', W)


# Simple test on the integral of u
result = gf.asm('generic', mim, 0, "u", -1, md)
if (abs(result-1) > 1e-8) : print("Bad value"); exit(1)

# Single contraction and comparison with Trace
result1 = gf.asm('generic', mim, 0,
                 "Def P(a):=a*(a'); Contract(P(Grad_v), 1, 2)", -1, md)
result2 = gf.asm('generic', mim, 0,
                 "Def P(a):=a*(a'); Trace(P(Grad_v))", -1, md)
if (abs(result1-result2) > 1e-8) : print("Bad value"); exit(1)

# Constant order 3 tensor contraction test
result1 = gf.asm('generic', mim, 0,
                 "Contract([[[1,1],[2,2]],[[1,1],[2,2]]], 1, 2)", -1, md)
result2 = np.array([3., 3.]);
if (np.linalg.norm(result1-result2) > 1e-8) : print("Bad value"); exit(1)

# Single contraction, comparison with "*"
result1 = gf.asm('generic', mim, 0, "Contract(Grad_v, 2, Grad_u, 1)", -1, md)
result2 = gf.asm('generic', mim, 0, "Grad_v * Grad_u", -1, md)
if (np.linalg.norm(result1-result2) > 1e-8) : print("Bad value"); exit(1)

# Double contraction order one expression, comparison with ":"
result1 = gf.asm('generic', mim, 1,
                 "Contract(Grad_v, 1, 2, Grad_Test_v, 1, 2)", -1, md)
result2 = gf.asm('generic', mim, 1, "Grad_v : Grad_Test_v", -1, md)
if (np.linalg.norm(result1-result2) > 1e-8) : print("Bad value"); exit(1)

# Double contraction order two expression, comparison with ":"
result1 = gf.asm('generic', mim, 2,
                 "Contract(Grad_Test2_v, 1, 2, Grad_Test_v, 1, 2)", -1, md)
result2 = gf.asm('generic', mim, 2, "Grad_Test2_v : Grad_Test_v", -1, md)
if (np.linalg.norm(result1.full()-result2.full()) > 1e-8) :
  print("Bad value"); exit(1)
result1 = gf.asm('generic', mim, 2,
                 "Contract(Grad_Test_v, 2, 1, Grad_Test2_v, 2, 1)", -1, md)
if (np.linalg.norm(result1.full()-result2.full()) > 1e-8) :
  print("Bad value"); exit(1)

print('\nAssembly string "Def P(u):= Grad(u); P(Grad(u)+[1;1])" gives:')
res = gf.asm('expression analysis', 'Def P(u):= Grad(u); P(Grad(u)+[1;1])',
             mim, 2, md)
if (res != "(Hess_u)"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_u\')" gives:')
res = gf.asm('expression analysis', "Grad(Grad_u')",  mim, 2, md)
if (res != "(Reshape(Hess_u, 1, 2, 2))"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Sym(Grad_w))" gives:')
res = gf.asm('expression analysis', "Grad(Sym(Grad_w))",  mim, 2, md)
if (res != "((Hess_w+(Hess_w'))*0.5)"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Skew(Grad_w))" gives:')
res = gf.asm('expression analysis', "Grad(Skew(Grad_w))",  mim, 2, md)
if (res != "((Hess_w-(Hess_w'))*0.5)"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_w*Grad_u)" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w*Grad_u)",  mim, 2, md)
print(res)
if (res != "(Contract(Hess_w, 2, Grad_u, 1)+(Grad_w.Hess_u))"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(u*Grad_w)" gives:')
res = gf.asm('expression analysis', "Grad(u*Grad_w)",  mim, 2, md)
if (res != "((Grad_w@Grad_u)+(u*Hess_w))"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_w:Id(meshdim))" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w:Id(meshdim))",  mim, 2, md)
if (res != "(Contract([[1,0],[0,1]], 1, 2, Hess_w, 1, 2))"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_w:Id(meshdim))" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w@Grad_v)",  mim, 2, md)
if (res != "(Index_move_last((Hess_w@Grad_v), 3)+(Grad_w@Hess_v))"):
  print("Bad gradient"); exit(1)
  
print('\nAssembly string "Grad(Grad_w.Grad_w)" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w.Grad_w)",  mim, 2, md)
if (res !=
    "(Index_move_last(Contract(Hess_w, 2, Grad_w, 1), 2)+(Grad_w.Hess_w))"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_w./Grad_w)" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w./Grad_w)",  mim, 2, md)
if (res !=
    "((Hess_w./(Grad_w@[1,1]))-(((Grad_w./sqr(Grad_w))@[1,1]).*Hess_w))"):
  print("Bad gradient"); exit(1)
  
print('\nAssembly string "Grad(Grad_w/u)" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w/u)",  mim, 2, md)
if (res != "((Hess_w/u)-((Grad_w/sqr(u))@Grad_u))"):
  print("Bad gradient"); exit(1)
  
print('\nAssembly string "Grad([u,u; 2,1; u,u])" gives:')
res = gf.asm('expression analysis', "Grad([u,u; 2,1; u,u])",  mim, 2, md)
if (res != "([[[Grad_u(1),0,Grad_u(1)],[Grad_u(1),0,Grad_u(1)]],[[Grad_u(2),0,Grad_u(2)],[Grad_u(2),0,Grad_u(2)]]])"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad([[u,2,u],[u,1,u]])" gives:')
res = gf.asm('expression analysis', "Grad([[u,2,u],[u,1,u]])",  mim, 2, md)
if (res != "([[[Grad_u(1),0,Grad_u(1)],[Grad_u(1),0,Grad_u(1)]],[[Grad_u(2),0,Grad_u(2)],[Grad_u(2),0,Grad_u(2)]]])"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad([u;u])" gives:')
res = gf.asm('expression analysis', "Grad([u,u])",  mim, 2, md)
if (res != "([[Grad_u(1),Grad_u(1)],[Grad_u(2),Grad_u(2)]])"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Reshape(Grad_w, 1, 4))" gives:')
res = gf.asm('expression analysis', "Grad(Reshape(Grad_w, 1, 4))",  mim, 2, md)
if (res != "(Reshape(Hess_w, 1, 4, 2))"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Grad_w(1,2))" gives:')
res = gf.asm('expression analysis', "Grad(Grad_w(1,2))",  mim, 2, md)
if (res != "(Hess_w(1, 2, :))"): print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Index_move_last(Grad_w, 1))" gives:')
res = gf.asm('expression analysis', "Grad(Index_move_last(Grad_w, 1))", mim, 2, md)
if (res != "(Swap_indices(Index_move_last(Hess_w, 1), 2, 3))"):
  print("Bad gradient"); exit(1)

print('\nAssembly string "Grad(Contract(Grad_w, 1, 2, Grad_w, 1, 2))" gives:')
res = gf.asm('expression analysis', "Grad(Contract(Grad_w, 1, 2, Grad_w, 1, 2))", mim, 2, md)
if (res != "(Contract(Hess_w, 1, 2, Grad_w, 1, 2)+Contract(Grad_w, 1, 2, Hess_w, 1, 2))"):
  print("Bad gradient"); exit(1)


str = "Grad(sin(u))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((cos(u)@[1,1]).*Grad_u)"): print("Bad gradient"); exit(1)

str = "Grad(cos(Grad_u))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((DER_PDFUNC_COS(Grad_u)@[1,1]).*Hess_u)"):
  print("Bad gradient"); exit(1)
  
str = "Grad(min(v, 2*v))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 0, md)
if (res != "(((DER_PDFUNC2_MAX(v, (2*v))@[1,1]).*Grad_v)+((DER_PDFUNC1_MAX(v, (2*v))@[1,1]).*(2*Grad_v)))"):
  print("Bad gradient"); exit(1)
  
str = "Grad(Norm(v))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 1, md)
if (res != "(Derivative_1_Norm(v).Grad_v)"):
  print("Bad gradient"); exit(1)

str = "Diff((v*u).v, v)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)

str = "Diff((v*u).v,v,[0, 1, 3])"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((v.([0,1,3]*u))+((v*u).[0,1,3]))"):
  print("Bad gradient"); exit(1)

str = "Diff((w*u).Grad_u, u, 3)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "(Grad_u.(w*3))"):
  print("Bad gradient"); exit(1)

str = "Diff((w*u).Grad_u, u, X.w)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((Grad_u.(w*(X.w)))+((w*u).((w.[[1,0],[0,1]])+(X.Grad_w))))"):
  print("Bad gradient"); exit(1)

str = "Diff((w*u).Grad_u,u,X(1))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((Grad_u.(w*X(1)))+((w*u).[1,0]))"):
  print("Bad gradient"); exit(1)
  
str = "Def GradU(u):=Grad_w+Grad_u; GradU(w)(2,2)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "((Grad_w+Grad_w)(2, 2))"):
  print("Bad gradient"); exit(1)

str = "Def GradU:=Grad_w; GradU(2,2)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 2, md)
if (res != "(Grad_w(2, 2))"):
  print("Bad gradient"); exit(1)

str = "Grad(u*Test_u)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 1, md)

str = "Hess(u)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm('expression analysis', str,  mim, 1, md)
if (res != "(Hess_u)"):
  print("Should be Hess_u"); exit(1)

str = "Diff(u*Div(w),w,3*w)"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm_expression_analysis(str, mim, 0, md)
if (res != "(u*(Trace((3*Grad_w))))"):
  print("Wrong Diff result"); exit(1)

str = "Diff((Grad_w+Grad_w'-Id(2)*u):Grad(w),u,Norm(v))"; print('\nAssembly string "%s" gives:' % str)
res = gf.asm_expression_analysis(str, mim, 0, md)
if (res != "((-([[1,0],[0,1]]*Norm(v))):Grad_w)"):
  print("Wrong Diff result"); exit(1)

# A component of a test function, assembled as its contraction with a unit
# vector or matrix (the fused assembly)
for order, s1, s2 in ((1, "u*Test_v(2)", "u*(Test_v.[0;1;0])"),
                      (1, "u*Grad_Test_w(2,1)", "u*(Grad_Test_w:[0,0;1,0])"),
                      (2, "Test_v(1)*Test2_w(2)",
                       "(Test_v.[1;0;0])*(Test2_w.[0;1])")):
  A = gf.asm('generic', mim, order, s1, -1, md)
  B = gf.asm('generic', mim, order, s2, -1, md)
  if order == 2: A = A.full(); B = B.full()
  if (np.abs(A - B).max() > 1e-14 * np.abs(B).max()):
    print("Wrong assembly of %s" % s1); exit(1)

# A tensor product by a factor of size 3 (unrolled contraction)
A = gf.asm('generic', mim, 2, "v.(Test2_v*(v.Test_v))", -1, md).full()
B = gf.asm('generic', mim, 2, "(v.Test2_v)*(v.Test_v)", -1, md).full()
if (np.abs(A - B).max() > 1e-14 * np.abs(B).max()):
  print("Wrong assembly of a tensor product"); exit(1)

# Predefined macros, with derivatives of any order
for s1, s2 in (("Norm_sqr(v)", "v.v"),
               ("Normalized(v).v", "sqrt(v.v)"),
               ("Matrix_i2(Id(2)+Grad_w)", "Det(Id(2)+Grad_w)")):
  for order in (0, 1, 2):
    A = gf.asm('generic', mim, order, s1, -1, md)
    B = gf.asm('generic', mim, order, s2, -1, md)
    if order == 2: A = A.full(); B = B.full()
    if (np.abs(A - B).max() > 1e-12 * np.abs(B).max()):
      print("Wrong assembly of %s (order %d)" % (s1, order)); exit(1)

# Comparison and logical operators (thresholds avoiding integration points)
for s1, s2 in (("(u > 1.13)*u", "pos_part(u-1.13)+1.13*Heaviside(u-1.13)"),
               ("(u <= 1.13 || X(1) > 0.53) && !(u < 0.57)",
                "max(Heaviside(1.13-u), Heaviside(X(1)-0.53))*Heaviside(u-0.57)"),
               ("2*u-1 >= u*X(2)+0.01", "Heaviside(2*u-1.01-u*X(2))")):
  A = gf.asm('generic', mim, 0, s1, -1, md)
  B = gf.asm('generic', mim, 0, s2, -1, md)
  if (abs(A - B) > 1e-14 * abs(B)):
    print("Wrong value of %s" % s1); exit(1)
A = gf.asm('generic', mim, 2, "(u > 1.13)*sqr(u)", -1, md).full()
B = gf.asm('generic', mim, 2, "(u > 1.13)*2*Test_u*Test2_u", -1, md).full()
if (np.abs(A - B).max() > 1e-14 * np.abs(B).max()):
  print("Wrong derivative of a comparison"); exit(1)
str = "(u > 1.13 && !(u >= 1.61))*u"
res = gf.asm('expression analysis', str, mim, 0, md)
if (abs(gf.asm('generic', mim, 0, res, -1, md)
        - gf.asm('generic', mim, 0, str, -1, md)) > 1e-14):
  print("Wrong printing of %s" % str); exit(1)

# Lazy conditional If(c, a, b)
for s1, s2, order in (
    ("If(u > 1.13, sqr(u), 2*u)", "(u > 1.13)*sqr(u) + (u <= 1.13)*2*u", 2),
    ("If(u > 1.13, log(u-1.13), 0)", "(u > 1.13)*log(max(u-1.13, 1e-300))", 0),
    ("If(X(1) > 0.53, Grad_u.Grad_Test_u, 0)", "(X(1) > 0.53)*Grad_u.Grad_Test_u", 2),
    ("If(u > 1.13, 1, 2)*u", "((u > 1.13)+2*(u <= 1.13))*u", 2),
    ("If(u > 1.13, sqr(Norm(Grad_u)), 0) + sqr(Norm(Grad_u))",
     "((u > 1.13)+1)*sqr(Norm(Grad_u))", 2)):
  A = gf.asm('generic', mim, order, s1, -1, md)
  B = gf.asm('generic', mim, order, s2, -1, md)
  if order == 2: A = A.full(); B = B.full()
  if (np.abs(A - B).max() > 1e-13 * np.abs(B).max()):
    print("Wrong assembly of %s (order %d)" % (s1, order)); exit(1)

# Ball and Von Mises projections: second derivative and finite differences
x0 = md.from_variables()
d = np.cos(np.arange(x0.size))
for s in ("Norm_sqr(Ball_projection(w, 0.3))",
          "Norm_sqr(Von_Mises_projection(Grad_w+Grad_w', 0.3))"):
  md.to_variables(x0 + 1e-6*d); g1 = gf.asm('generic', mim, 1, s, -1, md)
  md.to_variables(x0 - 1e-6*d); g2 = gf.asm('generic', mim, 1, s, -1, md)
  md.to_variables(x0)
  K = gf.asm('generic', mim, 2, s, -1, md).full()
  fd = (g1 - g2) / 2e-6
  if (np.abs(K @ d - fd).max() > 1e-6 * np.abs(fd).max()):
    print("Wrong second derivative of %s" % s); exit(1)

# Curl and Levi-Civita symbol
for s1, s2, order in (
    ("sqr(Curl_w)", "sqr(Grad_w(2,1)-Grad_w(1,2))", 2),
    ("Curl_w*Curl_Test_w", "(Grad_w(2,1)-Grad_w(1,2))*(Grad_Test_w(2,1)-Grad_Test_w(1,2))", 2),
    ("Curl_u.[1;2]", "Grad_u(2)-2*Grad_u(1)", 1),
    ("Levi_Civita(3)(3,1,2) - Levi_Civita(3)(1,3,2) + Levi_Civita(2)(1,2)", "3", 0)):
  A = gf.asm('generic', mim, order, s1, -1, md)
  B = gf.asm('generic', mim, order, s2, -1, md)
  if order == 2: A = A.full(); B = B.full()
  if (np.abs(A - B).max() > 1e-13 * max(1, np.abs(B).max())):
    print("Wrong assembly of %s (order %d)" % (s1, order)); exit(1)
m3 = gf.Mesh('regular simplices', *[np.linspace(0, 1, 3)]*3)
mf3 = gf.MeshFem(m3, 3); mf3.set_classical_fem(2)
mim3 = gf.MeshIm(m3, 4)
md3 = gf.Model('real'); md3.add_fem_variable('z', mf3)
md3.set_variable('z', md3.interpolation('[sin(X(2))*X(3); X(1)*X(1)*X(3); cos(X(1)+X(2))]', mf3))
C = "[Grad_z(3,2)-Grad_z(2,3); Grad_z(1,3)-Grad_z(3,1); Grad_z(2,1)-Grad_z(1,2)]"
A = gf.asm('generic', mim3, 2, "Curl_z.Curl_Test_z", -1, md3).full()
B = gf.asm('generic', mim3, 2, C+"."+C.replace("Grad_z", "Grad_Test_z"), -1, md3).full()
if (np.abs(A - B).max() > 1e-13 * np.abs(B).max()):
  print("Wrong assembly of the curl in 3D"); exit(1)

# Cofactor matrix
for mimc, mdc, F in ((mim, md, "(Id(2)+Grad_w)"), (mim3, md3, "(Id(3)+Grad_z)")):
  T = "Grad_Test_w" if mdc is md else "Grad_Test_z"
  for s1, order in (("Norm_sqr(Cof(F))", 0), ("Cof(F):T", 1),
                    ("Norm_sqr(Cof(F))", 1), ("Norm_sqr(Cof(F))", 2),
                    ("Cof(F)(1,2)*Det(F)", 2)):
    s1 = s1.replace("F", F).replace("T", T)
    s2 = s1.replace("Cof("+F+")", "(Det("+F+")*Inv("+F+")')")
    A = gf.asm('generic', mimc, order, s1, -1, mdc)
    B = gf.asm('generic', mimc, order, s2, -1, mdc)
    if order == 2: A = A.full(); B = B.full()
    if (np.abs(A - B).max() > 1e-11 * max(1, np.abs(B).max())):
      print("Wrong assembly of %s (order %d)" % (s1, order)); exit(1)
for s1, s2 in (("Cof([1,2;2,4])", "[4,-2;-2,1]"),
               ("Cof([1,2,3;2,4,6;1,1,1])", "[-2,4,-2;1,-2,1;0,0,0]"),
               ("Cof([1,2,3;2,4,6;3,6,9])", "0*Id(3)")):
  A = gf.asm('generic', mim, 0, "Norm_sqr(%s-%s)" % (s1, s2), -1, md)
  if (abs(A) > 1e-20):
    print("Wrong value of %s" % s1); exit(1)

# Contractions of tensors of order 3 (constant or not, with test functions)
md.add_initialized_data('A3', np.sin(np.arange(24.)))
md.add_initialized_data('B3', np.cos(np.arange(24.)))
A3 = np.sin(np.arange(24.)).reshape(2,3,4, order='F')
B3 = np.cos(np.arange(24.)).reshape(3,4,2, order='F')
for s, R in (("Reshape(A3,2,3,4):Reshape(B3,3,4,2)", np.einsum('ijk,jkl->il', A3, B3)),
             ("Reshape(A3,2,3,4):Reshape(B3,3,4,2)(:,:,1)", np.einsum('ijk,jk->i', A3, B3[:,:,0])),
             ("Contract(Reshape(A3,2,3,4),2,3,Reshape(B3,3,4,2),1,2)", np.einsum('ijk,jkl->il', A3, B3)),
             ("Contract(Reshape(A3,2,3,4),3,2,Reshape(B3,4,3,2),1,2)", np.einsum('ijk,kjl->il', A3, B3.reshape(4,3,2, order='F'))),
             ("Contract(Reshape(A3,2,3,4),1,3,Reshape(B3,3,4,2),3,2)", np.einsum('ijk,lki->jl', A3, B3))):
  for f, c in (("", 1), ("*(X(1)+X(2))", 1)):
    V = gf.asm('generic', mim, 0, s.replace(",2,3,4)", ",2,3,4)"+f, 1), -1, md)
    if (np.abs(np.asarray(V).flatten() - R.flatten(order='F')).max() > 1e-12 * np.abs(R).max()):
      print("Wrong contraction %s%s" % (s, f)); exit(1)
md.add_initialized_data('c3', [1., 2., 3.])
md.add_initialized_data('E6', np.arange(6.))
for T1, T2 in (("Test_w", "Test2_w"), ("Test2_w", "Test_w")):
  P = "(Grad_%s@c3)" % T1; Q = "((Grad_%s*Reshape(E6,2,3))@[1;-1])" % T2
  B = gf.asm('generic', mim, 2, "[1;2].(Grad_%s*(Grad_%s*(Reshape(E6,2,3)*c3)))" % (T1, T2), -1, md).full()
  for s in ("(%s:%s):[1,0;2,0]" % (P, Q), "Contract(%s,2,3,%s,1,2):[1,0;2,0]" % (P, Q),
            "Contract(%s,3,2,Swap_indices(%s,1,2),1,2):[1,0;2,0]" % (P, Q),
            "(Contract(Grad_%s,2,Grad_%s,1)*Reshape(E6,2,3)*c3).[1;2]" % (T1, T2)):
    A = gf.asm('generic', mim, 2, s, -1, md).full()
    if (np.abs(A - B).max() > 1e-12 * np.abs(B).max()):
      print("Wrong assembly of %s" % s); exit(1)

# Diag
for s1, s2 in (("Diag([1;2;3])", "[1,0,0;0,2,0;0,0,3]"),
               ("Diag([1,2;3,4])", "[1;4]"),
               ("Diag(Diag([1,2;3,4]))", "[1,0;0,4]")):
  A = gf.asm('generic', mim, 0, "Norm_sqr(%s-%s)" % (s1, s2), -1, md)
  if (abs(A) > 1e-20):
    print("Wrong value of %s" % s1); exit(1)
for s1, s2, order in (("Diag(Grad_w):[1;2]", "Grad_w:[1,0;0,2]", 0),
                      ("Diag(Grad_w):[1;2]", "Grad_w:[1,0;0,2]", 1),
                      ("Diag(w):Grad_Test_w", "w(1)*Grad_Test_w(1,1)+w(2)*Grad_Test_w(2,2)", 1),
                      ("Norm_sqr(Diag(Grad_w))", "sqr(Grad_w(1,1))+sqr(Grad_w(2,2))", 2),
                      ("Diag(Grad_w).Diag(Grad_Test_w)", "(Grad_w.*Id(2)):Grad_Test_w", 1),
                      ("Diag(Grad_Test2_w).Diag(Grad_Test_w)",
                       "(Grad_Test2_w.*Id(2)):Grad_Test_w", 2),
                      ("Diag(Test2_w):Diag(Test_w)", "Test2_w.Test_w", 2)):
  A = gf.asm('generic', mim, order, s1, -1, md)
  B = gf.asm('generic', mim, order, s2, -1, md)
  if order == 2: A = A.full(); B = B.full()
  if (np.abs(A - B).max() > 1e-12 * max(1, np.abs(B).max())):
    print("Wrong assembly of %s (order %d)" % (s1, order)); exit(1)

# Sqrtm and polar decomposition
for mimc, mdc, v, n in ((mim, md, "w", 2), (mim3, md3, "z", 3)):
  F = "(Id(%d)+Grad_%s/4)" % (n, v); C = "(%s'*%s)" % (F, F)
  for s in ("Norm_sqr(Sqrtm(%s)*Sqrtm(%s)-%s)" % (C, C, C),
            "Norm_sqr(Polar_R(F)'*Polar_R(F)-Id(n))", "sqr(Det(Polar_R(F))-1)",
            "Norm_sqr(Polar_R(F)*Polar_U(F)-F)", "Norm_sqr(Skew(Polar_U(F)))",
            "Norm_sqr(Sqrtm(Diag([4;9;16;25][1:n]))-Diag([2;3;4;5][1:n]))"):
    s = s.replace("F", F).replace("Id(n)", "Id(%d)" % n).replace("[1:n]", "")
    if n == 2: s = s.replace("[4;9;16;25]", "[4;9]").replace("[2;3;4;5]", "[2;3]")
    else: s = s.replace("[4;9;16;25]", "[4;9;16]").replace("[2;3;4;5]", "[2;3;4]")
    if gf.asm("generic", mimc, 0, s, -1, mdc) > 1e-24:
      print("Wrong value of %s" % s); exit(1)
  # Derivatives against finite differences
  W0 = mdc.variable(v); dW = np.sin(np.arange(W0.size)); h = 1e-6
  for s, order in (("Sqrtm(%s):[1,2,3;4,5,6;7,8,9]" % C, 1),
                   ("Polar_R(%s):Grad_Test_%s" % (F, v), 2)):
    if n == 2: s = s.replace("[1,2,3;4,5,6;7,8,9]", "[1,2;3,4]")
    D = gf.asm('generic', mimc, order, s, -1, mdc)
    I = mdc.interval_of_variable(v); I = slice(I[0], I[0] + I[1])
    D = D.full()[I, I] @ dW if order == 2 else D[I] @ dW
    mdc.set_variable(v, W0 + h*dW); P1 = gf.asm('generic', mimc, order-1, s, -1, mdc)
    mdc.set_variable(v, W0 - h*dW); P2 = gf.asm('generic', mimc, order-1, s, -1, mdc)
    mdc.set_variable(v, W0)
    if order == 2: P1 = P1[I]; P2 = P2[I]
    if np.abs(D - (P1 - P2) / (2*h)).max() > 1e-6 * np.abs(D).max():
      print("Wrong derivative of %s" % s); exit(1)

# Second derivatives of Expm, Logm, Sqrtm and Powm, Eig_sym
for mimc, mdc, v, n in ((mim, md, "w", 2), (mim3, md3, "z", 3)):
  F = "(Id(%d)+Grad_%s/4)" % (n, v); C = "(%s'*%s)" % (F, F)
  M = "[1,2;3,4]" if n == 2 else "[1,2,3;4,5,6;7,8,9]"
  for s in ("Norm_sqr(Powm(C, 0.5)-Sqrtm(C))", "Norm_sqr(Powm(C, 2)-C*C)",
            "Norm_sqr(Powm(C, -1)-Inv(C))", "Norm_sqr(Expm(Logm(C))-C)"):
    if gf.asm('generic', mimc, 0, s.replace("C", C), -1, mdc) > 1e-24:
      print("Wrong value of %s" % s); exit(1)
  W0 = mdc.variable(v); dW = np.sin(np.arange(W0.size)); h = 1e-5
  I = mdc.interval_of_variable(v); I = slice(I[0], I[0] + I[1])
  for W in (W0, 0*W0):  # 0*W0: C = Id, eigenvalues all equal
    mdc.set_variable(v, W)
    for s in ("Trace(Expm(C/2))+Expm(C/2):M", "Trace(Logm(C))+Logm(C):M",
              "Trace(Sqrtm(C))+Sqrtm(C):M", "Trace(Powm(C, 1.7))+Powm(C, -0.6):M",
              "Norm_sqr(Polar_U(F)-Id(n))"):
      s = s.replace("C", C).replace("F", F).replace("M", M).replace("Id(n)", "Id(%d)" % n)
      D = gf.asm('generic', mimc, 2, s, -1, mdc).full()[I, I] @ dW
      mdc.set_variable(v, W + h*dW); P1 = gf.asm('generic', mimc, 1, s, -1, mdc)[I]
      mdc.set_variable(v, W - h*dW); P2 = gf.asm('generic', mimc, 1, s, -1, mdc)[I]
      mdc.set_variable(v, W)
      if np.abs(D - (P1 - P2) / (2*h)).max() > 1e-6 * np.abs(D).max():
        print("Wrong second derivative of %s" % s); exit(1)
  mdc.set_variable(v, W0)
A = np.array([[4., 1., 2.], [1., -3., 0.5], [2., 0.5, 1.]])
md.add_initialized_data('A_eig', A.flatten())
V = gf.asm('generic', mim, 0, "Eig_sym(Reshape(A_eig,3,3))", -1, md)/gf.asm('generic', mim, 0, "1", -1, md)
if np.abs(V - np.linalg.eigvalsh(A)).max() > 1e-12:
  print("Wrong value of Eig_sym"); exit(1)

# GWFL errors: the expression, the caret and the message are in the exception
try:
  gf.asm('generic', mim, 1, "Grad_w:Grad_Test_w + Test_w", -1, md)
  print("No error for a wrong expression"); exit(1)
except Exception as e:
  lines = e.args[0].splitlines()
  if lines[-5:-3] != ["Grad_w:Grad_Test_w + Test_w", "-------------------^"] \
     or "different sizes" not in lines[-3]:
    print("Wrong error message: %s" % e.args[0]); exit(1)
md.add_macro('Sym_of(v)', 'Sym(v)')
try:
  gf.asm('generic', mim, 0, "1 + Sym_of(w)", -1, md)
  print("No error for a wrong macro call"); exit(1)
except Exception as e:
  lines = e.args[0].splitlines()
  if lines[-6:-1] != ["1 + Sym_of(w)", "----^", "in the expansion of the macro:",
                      "Def Sym_of(v):=Sym(v)", "---------------^"]:
    print("Wrong error message: %s" % e.args[0]); exit(1)
for s, order, msg in (("Grad_w:Grad_Test_u", 1, ["  Grad_w is a 2x2 matrix",
                                                  "  Grad_Test_u is a vector of size 2 (with Test_u)"]),
                      ("w > Id(2)", 0, ["Comparison of expressions of different sizes:",
                                        "  w is a vector of size 2", "  [1,0;0,1] is a 2x2 matrix"]),
                      ("Grad_w*Grad_Test_w", 1, ["  Grad_w*Grad_Test_w is a 2x2 matrix (with Test_w)"])):
  try:
    gf.asm('generic', mim, order, s, -1, md)
    print("No error for %s" % s); exit(1)
  except Exception as e:
    if e.args[0].splitlines()[-len(msg):] != msg:
      print("Wrong error message: %s" % e.args[0]); exit(1)
for s, order, last in (("Grad_ww:Grad_Test_w", 1, 'Unknown variable, function, operator or data "ww". Did you mean "w"?'),
                       ("Sqrt(2)*Test_u", 1, 'Unknown variable, function, operator or data "Sqrt". Did you mean "sqrt"?'),
                       ("Test_w.Test_w", 1, "A term of order 1 is linear in one test function (Test_u); a term "
                        "of order 2 in two, one of each order (Test_u and Test2_v)."),
                       ("1 + Test_u", 1, "  Test_u is a scalar (with Test_u)")):
  try:
    gf.asm('generic', mim, order, s, -1, md)
    print("No error for %s" % s); exit(1)
  except Exception as e:
    if e.args[0].splitlines()[-1] != last:
      print("Wrong error message: %s" % e.args[0]); exit(1)
