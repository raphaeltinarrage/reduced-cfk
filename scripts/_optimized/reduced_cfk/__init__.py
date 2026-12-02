"""Reduced Coxeter–Freudenthal–Kuhn refinement."""
from .mesh import Mesh, box_mesh, cross_polytope_boundary
from .quality import volumes, rms_fatness, diameters, quality_summary
from .resources import Limits
from .refinement import refine, RefinementResult
from .local import solve_local, build_model
from .combinatorics import cfk_facets, reduced_facets
from .grande import grande_facets

__version__ = "0.1.0"
