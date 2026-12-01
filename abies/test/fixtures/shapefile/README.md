# Shapefile import fixture

`scotland-point.shp` is a synthetic point at WGS84 longitude −4.32°, latitude
57.48°. Its coordinates are 420850.968965, 6371588.166734 in EPSG:32630
(WGS84 / UTM zone 30N). The matching `.prj` uses ESRI WKT, as supplied by
common GIS exports. Neither file contains user data.

The API and browser tests share this fixture to check automatic projection
recognition, companion grouping and the EPSG fallback when `.prj` is absent.
