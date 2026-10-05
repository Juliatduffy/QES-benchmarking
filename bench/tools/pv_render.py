"""Render a 3D picture of a QES-Winds output file with ParaView, no screen needed.

  module load paraview/5.7.0
  xvfb-run -a -s "-screen 0 1600x1000x24" paraview-mesa pvbatch --backend llvmpipe -- \
      bench/tools/pv_render.py <name>_windsOut.nc out.png
(run it inside a job or salloc session, not on the login node)

Shows solids (buildings and terrain, from icell) and streamlines colored by wind speed. The same steps work by hand in the ParaView GUI.
"""
import sys
from paraview.simple import *

nc, png = sys.argv[1], sys.argv[2]

reader = NetCDFReader(FileName=[nc])       # GUI: File > Open, "NetCDF Reader"
reader.Dimensions = '(z, y, x)'
reader.SphericalCoordinates = 0            # x, y, z are meters, not lat/lon
reader.UpdatePipeline()
b = reader.GetDataInformation().GetBounds()
print('arrays:', reader.PointData.keys(), ' bounds:', b)

view = GetActiveViewOrCreate('RenderView')
view.ViewSize = [1500, 950]
view.Background = [1, 1, 1]
view.OrientationAxesVisibility = 1

# Solid cells: icell 0 = building, 2 = terrain.  GUI: Filters > Threshold on icell.
# (qesWinds -m also writes a terrain .obj, but in v2.3.1 its triangle list is
# broken -- every face is the same triangle -- so the terrain is drawn from icell.)
for flag, color in ((0, [0.72, 0.70, 0.66]), (2, [0.55, 0.62, 0.45])):
    solid = Threshold(Input=reader)
    solid.Scalars = ['POINTS', 'icell']
    solid.ThresholdRange = [flag, flag]
    solid.UpdatePipeline()
    if solid.GetDataInformation().GetNumberOfCells() == 0:
        continue
    sd = Show(solid, view)
    sd.ColorArrayName = [None, '']         # solid color, not colored by data
    sd.DiffuseColor = color

calc = Calculator(Input=reader)            # GUI: Filters > Calculator
calc.ResultArrayName = 'wind'
calc.Function = 'u*iHat+v*jHat+w*kHat'

lut = None
cx, cy = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2
for zseed in (5.0, 25.0, 50.0):            # GUI: Filters > Stream Tracer, Line seed
    # Two seed lines through the middle (one along y, one along x), traced both
    # ways, so the picture works whatever the wind direction is.
    for p1, p2 in (([cx, b[2] + 4, zseed], [cx, b[3] - 4, zseed]),
                   ([b[0] + 4, cy, zseed], [b[1] - 4, cy, zseed])):
        st = StreamTracer(Input=calc, SeedType='High Resolution Line Source')
        st.Vectors = ['POINTS', 'wind']
        st.IntegrationDirection = 'BOTH'
        st.MaximumStreamlineLength = 3 * (b[1] - b[0])
        st.SeedType.Point1, st.SeedType.Point2 = p1, p2
        st.SeedType.Resolution = 30
        d = Show(st, view)
        ColorBy(d, ('POINTS', 'wind', 'Magnitude'))
        d.LineWidth = 1.6
        lut = GetColorTransferFunction('wind')
if lut:
    lut.ApplyPreset('Viridis (matplotlib)', True)
    bar = GetScalarBar(lut, view)
    bar.Title, bar.ComponentTitle = 'wind speed (m/s)', ''
    bar.TitleColor = bar.LabelColor = [0, 0, 0]
    bar.Visibility = 1

L = b[1] - b[0]
view.CameraFocalPoint = [cx, cy, 30]
view.CameraPosition = [cx - 1.1 * L, cy - 1.5 * L, 1.1 * L]
view.CameraViewUp = [0, 0, 1]
view.ResetCamera()
SaveScreenshot(png, view)
print('wrote', png)
