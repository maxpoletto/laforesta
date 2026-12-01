# DXF import fixtures

`cadastral-symbols.dxf` preserves the structure of the cadastral exports used
to investigate the import regression: an R12 file, named block definitions,
inserted control markers made of a point and circle, arrows made of lines,
and survey symbols made of lines and a point. It also contains an attached
attribute and ordinary parcel and road geometry between the inserts.
It covers a polygon closed by its flag, one closed by repeating its first
coordinate, an open polyline and a standalone line.

Symbol definitions come from the supplied cadastral sheets. Parcel geometry,
insertion coordinates, annotation text and layer names are artificial. The
layer names deliberately differ from the original Italian names so the tests
cannot pass by recognizing a particular layer.

The API regression test checks the complete imported parcel and road geometry
and the counts reported for discarded blocks and text. None of the symbol's
local coordinates may become drawing geometry. Layer names are varied across
languages in the test.
