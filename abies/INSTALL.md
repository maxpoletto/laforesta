# Install Abies

## Fresh local instance

From the directory containing `manage.py`, use Python 3.14 and a local filesystem
that supports SQLite WAL.

1. Install dependencies and create the local configuration.

   ```sh
   python3.14 -m venv .venv
   . .venv/bin/activate
   python -m pip install --require-hashes -r requirements.txt
   cp compose/.env.local.example compose/.env.local
   ```

   For local development and tests, use `requirements-dev.txt` in the
   install command above.

2. Set the site and brand names in `compose/.env.local`. Place `logo.png`,
   `favicon.gif` and `ipso-logo.gif` in `data/branding/`. Set
   `ABIES_IPSO_SECRET` if operators will use the Ipso app.

3. Create the database, link language-specific templates (currently only
   Italian), and create the first admin. The admin command prompts for credentials.

   ```sh
   make sync-branding
   make local
   make admin
   ```

   For non-interactive admin creation, set `DJANGO_SUPERUSER_USERNAME`,
   `DJANGO_SUPERUSER_EMAIL`, and `DJANGO_SUPERUSER_PASSWORD` in
   `compose/.env.local`.

4. Choose the initial data.

   - **Empty map.** Continue to step 5. Use **Impostazioni → Cartografia**
     to draw or import regions.
   - **Map file only.** Run `make geo MAP_GEOJSON=/path/to/map.geojson`.
     Supply a GeoJSON FeatureCollection of WGS84 Polygons or MultiPolygons
     with coordinates in longitude, latitude order. Put the region name in
     `properties.layer` and the parcel label in `properties.name`, for example
     `"Valverde"` and `"Valverde-01b"`. Several features may belong to
     the same parcel. Bosco lists a region once you import its parcel records
     from the CSV files below. Abies matches each boundary to its record by
     region and parcel name.
   - **Existing forestry records.** Place `regions.csv` (comprese) and
     `particelle.csv` (parcels) in `data/canonical/`. Parcels can use the
     six default economic classes (A–F). To supply your own classes, include
     `eclasses.csv`. Include `map.geojson` there if you have boundaries.
     Run `make load-canonical-data` to import them together. File formats and
     optional records are described in the [bootstrap guide](docs/bootstrap.md).

5. Run `make run-local` to start Django and the terrain worker. Open
   `http://127.0.0.1:8000/` and sign in. To inspect the installed map, open
   `/api/geo/map.geojson` while signed in.

## Hosted instance

The [hosted deployment guide](docs/deployment.md) covers host provisioning,
the first deploy and admin account, initial data, and scheduled backups.

## Satellite imagery

To obtain credentials for the optional Sentinel-2 layers in Bosco:

1. Create or sign in to your Copernicus Data Space Ecosystem account.
   [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/)
2. Open the Sentinel Hub Dashboard and go to **User Settings → OAuth
   clients → Create**. Give the client a name for this Abies installation
   and leave the single-page application option unchecked. Abies makes
   the requests on the server. [Sentinel Hub Dashboard](https://shapps.dataspace.copernicus.eu/dashboard/)
3. Copy the **Client ID** and **Client Secret** before closing the dialog.
   Copernicus displays the secret once.
   [Copernicus OAuth client instructions](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html#registering-oauth-client)

Sign in to Abies as an admin and save the pair under **Impostazioni →
Generali → Credenziali API satellitare**. For a local instance using live
credentials, set a unique, random `DJANGO_SECRET_KEY` in `compose/.env.local`
before starting Abies. After rotating that key, enter the Copernicus pair
again in **Generali**.

After the first sign-in and credential setup, the terrain worker checks
published parcel outlines and starts the historical backfill.
[Satellite refresh and historical coverage](docs/satellite-refresh.md)

## Detailed terrain models

The worker obtains the 10 m INGV model without credentials. For finer data,
open **Impostazioni → Cartografia → Dati dei terreni…**. **Esporta perimetri**
downloads request rectangles as GeoJSON or text for an external data portal.
The default 500 m margin covers terrain just beyond published parcels and roads.

Use **Importa DTM LiDAR** to upload GeoTIFFs or provider ZIP archives. Review
resolution, CRS and coverage, supply an EPSG correction if needed, and choose
which source takes precedence where data overlaps. After confirmation, the
worker prepares hillshade tiles and printed contours. Ready hillshade choices
appear in the basemap selector in both Cartografia and Bosco.
[Sources, storage and backups](docs/terrain-models.md)
