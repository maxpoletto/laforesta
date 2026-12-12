"""Italian UI strings for Abies."""

# ---------------------------------------------------------------------------
# Button / control labels (used by templates via the `S` context processor
# and by Python views).  Names mirror the JS-side constants in
# apps/base/static/base/js/strings_it.js so the same logical label has the
# same name on both sides of the membrane.
# ---------------------------------------------------------------------------

SAVE = 'Salva'
SAVE_AND_CONTINUE = 'Salva e continua'
CANCEL = 'Annulla'
SATELLITE_CREDENTIALS = 'Credenziali API satellitare'
SATELLITE_CREDENTIALS_REVISION = 'Revisione'
SATELLITE_CLIENT_ID = 'Identificativo Copernicus'
SATELLITE_CLIENT_SECRET = 'Chiave segreta Copernicus'
SATELLITE_TEST_CREDENTIALS = 'Verifica credenziali'
SATELLITE_REMOVE_CREDENTIALS = 'Elimina credenziali'
SATELLITE_CREDENTIALS_REQUIRED = 'Inserisci l’identificativo e la chiave segreta Copernicus.'
SATELLITE_CREDENTIALS_REJECTED = 'Copernicus non ha accettato le credenziali.'
SATELLITE_CREDENTIALS_TEST_FAILED = 'Non è stato possibile contattare Copernicus. Riprova.'
SATELLITE_CREDENTIALS_TESTED = 'Credenziali verificate.'
SATELLITE_CREDENTIALS_SAVED = 'Credenziali aggiornate.'
SATELLITE_CREDENTIALS_STALE = 'Le credenziali sono state modificate. Controlla i valori e riprova.'
TERRAIN_REFRESH = 'Aggiorna strati'
TERRAIN_DATA = 'Dati dei terreni'
TERRAIN_DATASET = 'Modello del terreno'
TERRAIN_DATASET_REVISION = 'Revisione del modello del terreno'
TERRAIN_UPLOAD_INVALID = 'Caricamento non valido o troppo grande. Seleziona file GeoTIFF o ZIP con DTM.'
TERRAIN_UPLOAD_RETRY = 'Il file caricato non corrisponde al tentativo precedente. Selezionalo di nuovo.'
TERRAIN_IMPORT_FAILED = 'Impossibile completare l’importazione DTM. Controlla i file o riprova.'
TERRAIN_RASTER_INVALID = 'Il file non è un DTM GeoTIFF valido con elevazioni utilizzabili.'
TERRAIN_CRS_MISSING = 'Il sistema di coordinate non è disponibile. Specifica il codice EPSG e ripeti la verifica.'
TERRAIN_IMPORT_NOT_READY = 'Attendi la verifica di tutti i file prima di confermare.'
TERRAIN_OVERLAP_REQUIRED = 'Scegli quali dati usare nelle aree sovrapposte.'
TERRAIN_REVIEW_STALE = 'I dati del terreno sono cambiati. Ripeti la verifica prima di confermare.'
TERRAIN_EXPORT_INVALID = 'Seleziona comprese con geometrie pubblicate e un margine tra 0 e 10000 metri.'
TERRAIN_EXPORT_MARGIN = 'Margine (m)'
TERRAIN_EXPORT_SOUTHWEST = 'Sud-ovest (latitudine, longitudine WGS84)'
TERRAIN_EXPORT_NORTHEAST = 'Nord-est (latitudine, longitudine WGS84)'
TERRAIN_EXPORT_BBOX = 'BBOX (ovest,sud,est,nord; separatore decimale: punto)'
TERRAIN_REFRESH_AUDIT = 'Aggiornamento dati dei terreni'
TERRAIN_REFRESH_NO_PARCELS = 'La compresa deve avere almeno una particella con confini pubblicati.'
TERRAIN_STATE_QUEUED = 'In attesa'
TERRAIN_STATE_RUNNING = 'In elaborazione'
TERRAIN_STATE_CURRENT = 'Completato'
TERRAIN_STATE_WAITING = 'In attesa di credenziali'
TERRAIN_STATE_FAILED = 'Non riuscito'
TERRAIN_STATE_EMPTY = 'Nessuna immagine'
TERRAIN_REFRESH_MESSAGES = {
    'queued': 'Aggiornamento in attesa.',
    'running': 'Aggiornamento in elaborazione.',
    'current': 'Dati dei terreni aggiornati.',
    'credentials': 'Servono credenziali Copernicus valide.',
    'failed': 'Aggiornamento non riuscito. Puoi riprovare.',
    'empty': 'Nessuna immagine disponibile per questa compresa.',
}
TERRAIN_REFRESH_FAILURES = {
    'auth': 'Impossibile ottenere l’accesso a Copernicus.',
    'rejected': 'Copernicus ha rifiutato le credenziali. Un amministratore può verificarle in Impostazioni → Generali.',
    'catalog': 'Impossibile cercare le immagini nel catalogo Copernicus.',
    'download': 'Impossibile scaricare le immagini da Copernicus.',
    'geometry': 'Impossibile elaborare la geometria della compresa. Verifica i confini pubblicati.',
    'grid_size': 'L’area da aggiornare è troppo estesa. Verifica i confini e le strade della compresa.',
    'storage': 'Impossibile leggere o scrivere i file delle immagini sul server.',
    'processing': 'Impossibile elaborare le immagini satellitari.',
    'hillshade': 'Impossibile elaborare i modelli del terreno. Controlla i dati importati o riprova.',
    'map_context': 'Impossibile aggiornare strade, acque e curve di livello delle mappe stampabili.',
}
TERRAIN_REFRESH_QUOTA = 'Copernicus ha raggiunto il limite di richieste. Riprova più tardi.'
TERRAIN_REFRESH_HTTP_STATUS = '{message} (HTTP {status}).'
CONFIRM = 'Conferma'
DISMISS = 'Chiudi'
APP_UPDATE_AVAILABLE = 'È disponibile una nuova versione di Abies. Aggiorna la pagina per continuare.'
APP_RELOAD_PAGE = 'Aggiorna pagina'
ACTION_EDIT = 'Modifica'
ACTION_PROPERTIES = 'Proprietà'
ACTION_DELETE = 'Elimina'
EXPORT = 'Esporta'
EXPORT_ALL = 'Esporta tutto'
IMPORT_CSV = 'Importa CSV'
IMPORT_LABEL = 'Importa'
FILTER_LABEL = 'Filtra'
CARTOGRAPHY_GROUP_VISIBLE = 'Visibili'
CARTOGRAPHY_DRAWING_ACTIONS = 'Azioni disegni'
CARTOGRAPHY_CLEAR_ALL = 'Elimina tutti i disegni…'
SEARCH_PLACEHOLDER = 'Cerca…'
TAB_DETAILS = 'Dettagli'
LABEL_CSV_FILE = 'File CSV'

# ---------------------------------------------------------------------------
# Shell / chrome
# ---------------------------------------------------------------------------

DELETE_CONFIRM = 'I dati cancellati non potranno essere recuperati. Confermi?'
ERROR_CONFLICT = 'Il record è stato modificato da un altro utente.'
ERROR_GENERIC = 'Errore imprevisto.'
ERROR_RATE_LIMIT = 'Troppe richieste. Riprovare tra un minuto.'
ERR_JSON_INVALID = 'Richiesta JSON non valida.'
ERR_JSON_FIELD_INVALID = 'Formato o valore dei dati non valido.'
ERR_OBSERVATION_PHOTO_INVALID = 'Foto non valida o formato immagine non supportato.'
ERR_OBSERVATION_PHOTO_BYTES = 'La foto supera il limite di dimensione consentito.'
ERR_OBSERVATION_UPLOAD_BYTES = 'Le foto superano il limite complessivo di caricamento.'
ERR_OBSERVATION_PHOTO_PIXELS = 'La risoluzione della foto supera il limite consentito.'
ERR_OBSERVATION_PHOTO_COUNT = 'Sono consentite al massimo {} foto.'
ERR_USER_ROLE_INVALID = 'Ruolo utente non valido.'
ERR_LOGIN_METHOD_INVALID = 'Metodo di accesso non valido.'

# Ipso import inbox.
IPSO_INBOX_TITLE = 'Importazione'
IPSO_COL_RECEIVED = 'Ricevuto'
IPSO_COL_IMPORTED = 'Importato'
IPSO_COL_IMPORTED_BY = 'Importato da'
IPSO_COL_SESSION = 'Sessione'
IPSO_COL_MODE = 'Modalità'
IPSO_COL_OPERATOR = 'Operatore'
IPSO_COL_RECORDS = 'Righe'
IPSO_MODE_MARTELLATE_LABEL = 'Martellate'
IPSO_MODE_SAMPLES_LABEL = 'Rilevamenti predefiniti'
IPSO_MODE_FREE_SURVEY_LABEL = 'Rilevamenti liberi'
IPSO_MODE_POINTS_LABEL = 'Rilevamento punti'
IPSO_ERR_POINT_INVALID = 'Posizione {}: dati del rilevamento non validi.'
IPSO_ERR_UPLOAD_PAGE = 'Pagina di caricamento non valida o in conflitto con i dati ricevuti.'
IPSO_MODE_OBSERVATIONS_LABEL = 'Osservazioni'
IPSO_HISTORY_MARK_LABEL = 'Martellata: {} {} ({})'
IPSO_HISTORY_FLAG_DAMAGED = 'catastrofate'
IPSO_HISTORY_FLAG_UNHEALTHY = 'fitosanitario'
IPSO_HISTORY_FLAG_PSR = 'psr'
IPSO_HISTORY_SURVEY_LABEL = 'Rilevamento: {} ({})'
IPSO_REFERENCE_LEGACY_CONVERTED = 'Convertito da CSV storico'
IPSO_COL_STATE = 'Stato'
IPSO_COL_WORK_PACKAGE = 'Contesto'
IPSO_COL_REFERENCE = 'Riferimento'
IPSO_COL_TARGET = 'Destinazione'
IPSO_COL_ERROR = 'Errore'
IPSO_STATE_RECEIVED = 'Da importare'
IPSO_STATE_IMPORTED = 'Importato'
IPSO_STATE_REJECTED = 'Rifiutato'
IPSO_STATE_CONFLICT = 'Conflitto'
IPSO_ERR_UPLOAD_NOT_REJECTABLE = 'Solo i caricamenti da importare possono essere rifiutati.'
IPSO_ERR_IMPORTED_CANNOT_EDIT_MODE = 'Un caricamento importato non può cambiare modalità.'
IPSO_ERR_MODE_UNSUPPORTED = 'Modalità non supportata.'
IPSO_ERR_UPLOAD_NOT_RECEIVED = 'Solo i caricamenti da importare possono essere importati.'
IPSO_ERR_INVALID_MARTELLATE_TARGET = 'Destinazione non valida per Martellate.'
IPSO_ERR_INVALID_SAMPLES_TARGET = 'Destinazione non valida per Campionamenti.'
IPSO_ERR_INVALID_FREE_SURVEY_TARGET = 'Destinazione non valida per Rilevamenti liberi.'
IPSO_ERR_SAMPLES_TARGET_GRID_MISMATCH = 'Il rilevamento selezionato usa una griglia diversa da quella scelta in Ipso.'
IPSO_REJECT_DEFAULT_REASON = 'Rifiutato in revisione Abies.'
IPSO_ERR_DUPLICATE_SESSION_CONTENT = 'ID sessione duplicato con contenuto diverso.'
IPSO_ERR_SECURITY_NOT_CONFIGURED = 'Token Ipso non configurato.'
IPSO_ERR_UPLOAD_TOO_LARGE = 'Caricamento troppo grande.'
IPSO_ERR_UPLOAD_JSON_MISSING = 'File upload.json non trovato.'
IPSO_ERR_UPLOAD_JSON_INVALID = 'File upload.json non valido.'
IPSO_ERR_UPLOAD_SHA_MISSING = 'File upload.sha256 non trovato.'
IPSO_ERR_UPLOAD_SHA_INVALID = 'File upload.sha256 non valido.'
IPSO_ERR_UPLOAD_CHECKSUM_MISMATCH = 'Checksum del caricamento non corrispondente.'
IPSO_ERR_UPLOAD_PHOTO_MISSING = 'Foto mancante: {}.'
IPSO_ERR_UPLOAD_PHOTO_CHECKSUM = 'Checksum foto non corrispondente: {}.'
IPSO_ERR_UPLOAD_PHOTO_UNSUPPORTED = 'Tipo foto non supportato: {}.'
IPSO_ERR_IMPORT_RECORDS_ARRAY = 'Il campo records deve essere un array.'
IPSO_ERR_RECORDS_EMPTY = 'Il campo records deve contenere almeno una riga.'
IPSO_ERR_RECORDS_TOO_MANY = 'Il campo records può contenere al massimo {} righe.'
IPSO_ERR_IMPORT_RECORD_INVALID = 'Riga {}: formato non valido.'
IPSO_ERR_IMPORT_RECORD_PARCEL_NOT_FOUND = 'Riga {}: particella non trovata.'
IPSO_ERR_IMPORT_RECORD_REGION_NOT_FOUND = 'Riga {}: compresa non trovata.'
IPSO_ERR_IMPORT_RECORD_SPECIES_NOT_FOUND = 'Riga {}: specie non trovata.'
IPSO_ERR_IMPORT_RECORD_COPPICE_MARTELLATE = 'Riga {}: particella cedua non valida per Martellate.'
IPSO_ERR_IMPORT_RECORD_MARK_TARGET_MISMATCH = 'Riga {}: particella fuori dalla destinazione selezionata.'
IPSO_ERR_IMPORT_RECORD_AREA_NOT_FOUND = 'Riga {}: area di saggio non trovata.'
IPSO_ERR_IMPORT_RECORD_AREA_OUT_OF_SURVEY = 'Riga {}: area di saggio fuori dal rilevamento selezionato.'
IPSO_ERR_IMPORT_RECORD_AREA_PARCEL_MISMATCH = 'Riga {}: area di saggio e particella non corrispondono.'
IPSO_ERR_IMPORT_RECORD_SAMPLE_FIELDS_INVALID = 'Riga {}: dati campionamento non validi.'
IPSO_ERR_IMPORT_RECORD_COORDS_REQUIRED = 'Riga {}: Lat e Lon obbligatorie.'
IPSO_ERR_IMPORT_RECORD_PAI_NUMBER_DUPLICATE = 'Riga {}: numero PAI già presente nella particella.'
IPSO_ERR_IMPORT_RECORD_SAMPLE_NUMBER_DUPLICATE = 'Riga {}: numero albero/pollone già presente nel campione.'
IPSO_ERR_IMPORT_MARK_CONFLICT = 'Numero già utilizzato in questa martellata.'
IPSO_ERR_IMPORT_CONTEXT_CHANGED = 'Il caricamento o la destinazione è cambiato. Ricarica la pagina e riprova.'
IPSO_ERR_IMPORT_SAMPLE_CONFLICT = 'Numero albero/pollone già presente nel campione.'
IPSO_ERR_IMPORT_PAI_NUMBER_CONFLICT = 'Numero PAI già presente nella particella.'
IPSO_ERR_IMPORT_OBSERVATION_CONFLICT = 'Osservazione già importata.'
IPSO_ERR_JSON_MALFORMED = 'JSON non valido.'
IPSO_ERR_PAYLOAD_OBJECT = 'Il payload deve essere un oggetto.'
IPSO_ERR_CSV_TEXT_STRING = 'csv_text deve essere una stringa quando presente.'
IPSO_ERR_HEADER_SESSION_MISMATCH = (
    'X-Ipso-Session-Id non corrisponde a session.session_id.'
)
IPSO_ERR_SESSION_ID_UUID = 'session_id deve essere un UUID.'
IPSO_ERR_SCHEMA_VERSION_UNSUPPORTED = 'schema_version non supportata.'
IPSO_ERR_RECORD_OBJECT = 'Riga {}: deve essere un oggetto.'
IPSO_ERR_RECORD_DATE_INVALID = 'Riga {}: date deve essere YYYY-MM-DD.'
IPSO_ERR_RECORD_D_CM_POSITIVE = 'Riga {}: d_cm deve essere positivo.'
IPSO_ERR_RECORD_H_M_POSITIVE = 'Riga {}: h_m deve essere positivo.'
IPSO_ERR_RECORD_NUMBER_INVALID = 'Riga {}: numero non valido.'
IPSO_ERR_RECORD_NUMBER_POSITIVE = 'Riga {}: numero deve essere positivo.'
IPSO_ERR_RECORD_NUMBER_REQUIRED = 'Riga {}: numero obbligatorio.'
IPSO_ERR_RECORD_SAMPLE_AREA_REQUIRED = 'Riga {}: area di saggio obbligatoria.'
IPSO_ERR_RECORD_TEXT_REQUIRED = 'Riga {}: testo obbligatorio.'
IPSO_ERR_RECORD_CATEGORY_REQUIRED = 'Riga {}: selezionare almeno una categoria.'
IPSO_ERR_RECORD_CATEGORY_IDS_INVALID = 'Riga {}: categorie non valide.'
IPSO_ERR_RECORD_PHOTOS_INVALID = 'Riga {}: foto non valide.'
IPSO_ERR_RECORD_SAMPLE_FIELDS_INVALID = 'Riga {}: campi campionamento non validi.'
IPSO_ERR_RECORD_HYPSO_ONLY_MARTELLATE = (
    'Riga {}: hypso_param_set_id è valido solo per martellate.'
)
IPSO_ERR_UNKNOWN_SPECIES_ID = 'species_id sconosciuto: {}.'
IPSO_ERR_UNKNOWN_PARCEL_ID = 'parcel_id sconosciuto: {}.'
IPSO_ERR_UNKNOWN_SAMPLE_AREA_ID = 'Area di saggio sconosciuta: {}.'
IPSO_ERR_UNKNOWN_HYPSO_PARAM_SET_ID = 'hypso_param_set_id sconosciuto: {}.'
IPSO_ERR_UNKNOWN_OBSERVATION_CATEGORY_ID = 'Categoria osservazione sconosciuta: {}.'
IPSO_ERR_RECORD_PARCEL_REGION = 'Riga {}: parcel_id non appartiene a region_id.'
IPSO_ERR_RECORD_SAMPLE_AREA_PARCEL = 'Riga {}: area di saggio non appartiene alla particella.'
IPSO_ERR_FIELD_OBJECT = '{} deve essere un oggetto.'
IPSO_ERR_FIELD_ARRAY = '{} deve essere un array.'
IPSO_ERR_FIELD_REQUIRED = '{} è obbligatorio.'
IPSO_ERR_FIELD_STRING = '{} deve essere una stringa.'
IPSO_ERR_FIELD_INTEGER = '{} deve essere un intero.'
IPSO_ERR_FIELD_INTEGER_NULL = '{} deve essere un intero o null.'
IPSO_ERR_FIELD_BOOLEAN = '{} deve essere un booleano.'
IPSO_ERR_FIELD_NUMBER_NULL = '{} deve essere un numero o null.'
IPSO_ERR_FIELD_FINITE = '{} deve essere finito.'
IPSO_ERR_FIELD_DECIMAL = '{} deve essere un valore decimale.'
IPSO_ERR_FIELD_DECIMAL_FINITE = '{} deve essere un valore decimale finito.'

# Staged tree import review and recovery.
IPSO_MEASUREMENT_DATE_INVALID = 'data mancante o non valida (AAAA-MM-GG)'
IPSO_MEASUREMENT_DIAMETER_INVALID = 'diametro mancante o non valido (deve essere un numero intero positivo)'
IPSO_MEASUREMENT_HEIGHT_MISSING = 'altezza mancante'
IPSO_MEASUREMENT_HEIGHT_INVALID = 'altezza non valida (deve essere positiva)'
IPSO_ERR_IMPORT_MEASUREMENTS = 'Riga {}: {}.'
IPSO_STATE_PARTIAL = 'Importato parzialmente'
IPSO_IMPORT_PARTIAL_SUMMARY = 'Righe importate: {}. Righe escluse: {}.'
IPSO_IMPORT_REVIEW_CHANGED = 'La revisione non è più valida. Controlla i dati ed esporta nuovamente le righe escluse.'
IPSO_IMPORT_EXPORT_REQUIRED = 'Per sicurezza, esporta le righe escluse prima di importare quelle valide.'
IPSO_IMPORT_TOKEN_INVALID = 'Revisione non valida o scaduta. Riprova a importare.'
CSV_COL_IPSO_ROW = 'Riga Ipso'
CSV_COL_IMPORT_ERRORS = 'Motivi esclusione'
IPSO_REJECTED_CSV = 'righe_escluse_{}.csv'

IPSO_ERR_IMPORT_RECORD_DATE_AMBIGUOUS = 'Riga {}: date diverse per la stessa area di saggio; correggere il gruppo di righe.'
IPSO_ERR_IMPORT_RECORD_DERIVED_OVERFLOW = 'Riga {}: volume o massa calcolati troppo grandi; controllare le dimensioni.'
CSV_COL_IPSO_SOURCE = 'Dati originali Ipso'

IPSO_ERR_IMPORT_RECORD_FREE_DATE_AMBIGUOUS = 'Riga {}: date diverse nello stesso campione libero; correggere il gruppo di righe.'

IPSO_ERR_IMPORT_ROW = 'Riga {}: {}'
IPSO_MEASUREMENT_POSITION_INVALID = 'coordinate mancanti o non valide (Lat e Lon devono essere presenti insieme)'
IPSO_MEASUREMENT_ACCURACY_INVALID = 'precisione GPS non valida (deve essere un numero intero non negativo)'

IPSO_MEASUREMENT_SHOOT_INVALID = 'numero pollone non valido (deve essere un numero intero non negativo)'
IPSO_MEASUREMENT_L10_INVALID = 'L10 non valido (lascia vuoto oppure inserisci un numero intero positivo)'
IPSO_MEASUREMENT_PRESSLER_INVALID = 'coefficiente di Pressler non valido (deve essere positivo)'

ERR_LOGIN_INVALID = 'Nome utente o password non validi.'
ERR_OAUTH_LOGIN_NOT_ALLOWED = 'Accesso Microsoft non consentito. Contattare un amministratore.'

# Validation
ERR_DATE_REQUIRED = 'Data obbligatoria.'
ERR_DATE_INVALID = 'Data non valida.'
ERR_QUINTALS_POSITIVE = 'I quintali devono essere positivi.'
ERR_SPECIES_PCT_SUM = 'Le percentuali delle specie devono sommare a 100.'
ERR_TRACTOR_PCT_SUM = 'Le percentuali dei trattori devono sommare a 0 o 100.'
ERR_DATE_FUTURE = 'La data non può essere nel futuro.'
ERR_VDP_DUPLICATE = 'VDP {} è già utilizzato.'
ERR_NOT_FOUND = 'Record non trovato.'
ERR_FORBIDDEN = 'Non autorizzato.'
ERR_NONCE_INVALID = 'Identificativo della richiesta non valido.'
ERR_NONCE_REUSED = 'Identificativo già utilizzato per una richiesta diversa. Riapri il modulo e riprova.'
ERR_CREW_REQUIRED = 'Squadra obbligatoria.'
ERR_HOURS_POSITIVE = 'Le ore devono essere maggiori di zero.'
ERR_CREDITS_POSITIVE = 'I quintali devono essere maggiori di zero.'

# Column / field labels (used in audit digest and shared with JS)
COL_DATE = 'Data'
COL_TEXT = 'Testo'
COL_SOURCE = 'Origine'
COL_UPLOAD_SESSION = 'Sessione upload'
COL_CLIENT_RECORD_ID = 'ID record client'
COL_IMPORT_FINGERPRINT = 'Impronta import'
COL_OBSERVATION_CATEGORIES = 'Categorie'
COL_PHOTO_COUNT = 'Foto'
COL_SURVEY_DATE = 'Data di rilevamento'
COL_PARCEL = 'Particella'
COL_CREW = 'Squadra'
COL_PRODUCT = 'Tipo'
COL_QUINTALS = 'Q.li'
COL_HOURS = 'Ore'
COL_CREDITS_Q = 'Quintali'
COL_VOLUME_M3 = 'Volume (m³)'
COL_VDP = 'VDP'
COL_PROT = 'Prot'
COL_ID = 'ID'
COL_NOTE = 'Note'
COL_EXTRA_NOTE = 'Altre note'
COL_ACTIVE = 'Attivo'
COL_MINOR = 'Minore'
COL_CONIFER = 'Conifera'
COL_BROADLEAF = 'Latifoglia'
SPECIES_TYPE_UNCLASSIFIED = '—'
COL_BOTANICAL_TYPE = 'Tipo botanico'
LABEL_USERNAME = 'Nome utente'
LABEL_EMAIL = 'Email'
LABEL_ROLE = 'Ruolo'
# Display labels for the Role pulldown; distinct from the JS wire-format
# ROLE_* constants in `apps/base/static/base/js/constants.js`.
LABEL_ROLE_ADMIN = 'Amministratore'
LABEL_ROLE_WRITER = 'Redattore'
LABEL_ROLE_READER = 'Membro'
LABEL_NAME = 'Nome'
LABEL_NOTES = 'Note'
LABEL_MANUFACTURER = 'Marca'
LABEL_MODEL = 'Modello'
LABEL_TRACTOR_NAME = 'Trattore'
LABEL_VEHICLE = 'Mezzo'
LABEL_DENSITY = 'Densità (q/m³)'
LABEL_FIRST_NAME = 'Nome'
LABEL_LAST_NAME = 'Cognome'
LABEL_LOGIN_METHOD = 'Metodo di accesso'
LABEL_CREATED_AT = 'Creato il'
LABEL_MONTH = 'Mese'
LABEL_LANDING_PAGE = 'Pagina personale'
LABEL_DEFAULT_LANDING_PAGE = 'Pagina default'
LABEL_DIAMETER_CLASS_MODE = 'Classi diametriche'

SITE_SETTINGS = 'impostazioni sito'
DIAMETER_CLASSES_SAVED = 'Classi diametriche aggiornate.'
ERR_DIAMETER_CLASS_MODE_INVALID = 'Selezionare una modalità valida per le classi diametriche.'

# Audit
COL_TIMESTAMP = 'Data/Ora'
COL_USER = 'Utente'
COL_TABLE = 'Tabella'
COL_ACTION = 'Azione'
COL_OLD_VALUE = 'Valore precedente'
COL_NEW_VALUE = 'Valore successivo'

TABLE_HARVEST = 'Prelievo'
TABLE_USER = 'Utente'
TABLE_CREW = 'Squadra'
TABLE_TRACTOR = 'Trattore'
TABLE_SPECIES = 'Specie'
TABLE_OBSERVATION_CATEGORY = 'Categoria di osservazioni'
TABLE_ROAD_TYPE = 'Tipo di viabilità'
TABLE_OBSERVATION = 'Osservazione'
TABLE_HARVEST_PLAN = 'Piano di gestione'
TABLE_HARVEST_PLAN_ITEM = 'Voce di piano'
TABLE_HARVEST_TRANSITION = 'Transizione cantiere'
TABLE_PARCEL = 'Particella'
TABLE_SITE_SETTINGS = 'Impostazioni sito'
TABLE_SAMPLE_GRID = 'Griglia di campionamento'
TABLE_SAMPLE_AREA = 'Area di saggio'
TABLE_SURVEY = 'Rilevamento'
TABLE_SAMPLE = 'Campione'
TABLE_HYPSO_PARAM_SET = 'Parametri ipsometrici'
TABLE_HYPSO_PARAM = 'Parametro ipsometrico'
TABLE_MANNESI_HOURS = 'Ore squadre'
TABLE_MANNESI_CREDIT = 'Acconto squadre'
TABLE_MANNESI_CREDITS = 'Acconti squadre'
TABLE_IPSO_UPLOAD = 'Caricamento Ipso'

AUDIT_INSERT = 'Inserimento'
AUDIT_UPDATE = 'Modifica'
AUDIT_DELETE = 'Eliminazione'
AUDIT_HARVEST_SPECIES_MASSES = 'Specie (q)'
AUDIT_MARK_METADATA = 'Alberi martellati'
AUDIT_SAMPLE_MEASUREMENTS = 'Alberi campione'
MARK_NO_GROUP = 'Nessun gruppo'
MARK_UNNUMBERED = '(senza numero)'
ERR_MARK_BULK_FIELDS = 'Scegli almeno un campo da modificare o un ricalcolo.'
ERR_TREE_RECALCULATION_FIELDS = 'Scegli almeno un valore da ricalcolare.'
MARK_BULK_INTRO = 'Scegli i campi da modificare o i valori da ricalcolare.'
TREE_BULK_RECALCULATE_HEIGHTS = 'Ricalcola altezze'
TREE_BULK_RECALCULATE_VOLUMES = 'Ricalcola volumi'
TREE_BULK_RECALCULATE_MASS = 'Ricalcola masse'
TREE_BULK_RECALCULATE_HELP = 'Le altezze misurate restano invariate. Un’altezza aggiornata ricalcola anche volume e massa; un volume ricalcolato aggiorna anche la massa. Le masse usano il volume memorizzato e la densità corrente. Senza un’equazione disponibile i valori restano invariati.'
ERR_MARK_BULK_OPERATOR = 'Inserisci un operatore di non più di 100 caratteri.'
ERR_TREE_BULK_SELECTION = 'Selezione di alberi da modificare non valida.'

# Settings
PASSWORD_MISMATCH = 'Le password non coincidono.'
PASSWORD_CHANGED = 'Password modificata.'
PASSWORD_CURRENT = 'Password attuale'
PASSWORD_NEW = 'Nuova password'
PASSWORD_REPEAT = 'Ripeti password'
ERR_CURRENT_PASSWORD_REQUIRED = 'Password attuale obbligatoria.'
ERR_CURRENT_PASSWORD_INVALID = 'Password attuale non corretta.'
LANDING_PAGE_SAVED = 'Pagina iniziale aggiornata.'

HYPSO_SAVED = 'Parametri ipsometrici aggiornati.'
HYPSO_CLEARED = 'Parametri ipsometrici eliminati.'
BOSCO_PLAN_SOURCE_SAVED = 'Piano di taglio aggiornato.'
DENDROMETRY_SAVED = 'Parametri dendrometrici aggiornati.'
ERR_FUTURE_PLAN_REQUIRED = 'Selezionare un piano.'
ERR_DENDROMETRY_SURVEYS_REQUIRED = 'Seleziona almeno un rilevamento.'
ERR_PASSWORD_REQUIRED = 'Password obbligatoria.'
ERR_NAME_REQUIRED = 'Nome obbligatorio.'
ERR_USERNAME_REQUIRED = 'Nome utente obbligatorio.'
ERR_USERNAME_DUPLICATE = 'Nome utente già utilizzato.'
ERR_EMAIL_REQUIRED = 'Email obbligatoria.'
ERR_EMAIL_INVALID = 'Indirizzo email non valido.'
ERR_EMAIL_DUPLICATE = 'Email già utilizzata.'
ERR_LAST_ACTIVE_ADMIN = 'Deve rimanere almeno un amministratore attivo.'
ERR_DELETE_PROTECTED_ROW = 'Intervento non eliminabile: {identity} (ID {row_id}).'
ERR_DELETE_SELECTION_INVALID = 'Selezione da eliminare non valida.'
ERR_DELETE_SCOPE_INVALID = 'Seleziona il piano, intervento o rilevamento da cui eliminare le righe.'

ERR_ROW_ID_INVALID = 'ID riga non valido.'
ERR_CREW_NAME_DUPLICATE = 'Esiste già una squadra con questo nome.'
ERR_SPECIES_NAME_DUPLICATE = 'Esiste già una specie con questo nome.'
ERR_OBSERVATION_CATEGORY_NAME_DUPLICATE = 'Esiste già una categoria con questo nome.'
ERR_ROAD_TYPE_NAME_DUPLICATE = 'Esiste già un tipo di viabilità con questo nome.'
ERR_NAME_MAX_LENGTH = 'Il nome può contenere al massimo {} caratteri.'
ERR_PRODUCT_REQUIRED = 'Prodotto obbligatorio.'
ERR_LANDING_PAGE_INVALID = 'Pagina iniziale non valida.'
ERR_DENSITY_INVALID = 'La densità deve essere un numero positivo.'
ERR_PRESSLER_POSITIVE = 'Il coefficiente Pressler deve essere positivo.'
ERR_OTHER_NOT_MINOR = 'La specie "{}" non può essere contrassegnata come minore.'
ERR_OTHER_RENAME_FORBIDDEN = 'La specie "{}" non può essere rinominata.'
ERR_D_POSITIVE = 'Il diametro deve essere positivo.'
ERR_H_POSITIVE = 'L\'altezza deve essere positiva.'
ERR_TREE_NUMBER_REQUIRED = 'Numero albero obbligatorio.'
ERR_TREE_NUMBER_DUPLICATE = 'Numero albero {} già utilizzato in questo campione.'
ERR_TREE_ALREADY_IN_SAMPLE = (
    'Albero n.{} già presente in questo campione. Modifica la riga esistente.'
)
ERR_TRACTOR_NAME_DUPLICATE = 'Esiste già un mezzo con questo nome.'
ERR_GRID_NAME_REQUIRED = 'Nome griglia obbligatorio.'
ERR_GRID_NAME_DUPLICATE = 'Esiste già una griglia con questo nome.'
ERR_SURVEY_NAME_REQUIRED = 'Nome rilevamento obbligatorio.'
ERR_SURVEY_NAME_DUPLICATE = 'Esiste già un rilevamento con questo nome.'
ERR_SURVEY_GRID_REQUIRED = 'Selezionare una griglia.'
ERR_SURVEY_STRUCTURED_REQUIRED = (
    'Il rilevamento selezionato non ha una griglia di campionamento.'
)
ERR_SURVEY_UNSTRUCTURED_REQUIRED = (
    'Il rilevamento selezionato ha una griglia di campionamento.'
)
NO_SAMPLE_GRID = 'Nessuna (rilevamento libero)'
ERR_AREA_OUT_OF_SURVEY = (
    'L\'area di saggio non appartiene alla griglia del rilevamento.'
)
ERR_COPPICE_NO_SHOOTS = (
    'Inserire almeno un pollone per un albero ceduo.'
)
ERR_COPPICE_SHOOT_DUPLICATE = (
    'Pollone {} già rilevato in questo campione.'
)
ERR_GRID_AUTO_NO_POINTS = (
    'Nessun punto generato.  Esegui prima "Pianifica".'
)
ERR_GRID_AUTO_PARCEL_UNRESOLVED = (
    'Particella non trovata: {} / {}.'
)
ERR_AREA_NUMBER_REQUIRED = 'Numero area obbligatorio.'
ERR_AREA_NUMBER_DUPLICATE = 'Numero area già presente in questa compresa.'
ERR_PLAN_NAME_REQUIRED = 'Nome piano obbligatorio.'
ERR_PLAN_NAME_DUPLICATE = 'Esiste già un piano con questo nome.'
ERR_PLAN_YEAR_RANGE = 'Anno fine deve essere maggiore o uguale ad anno inizio.'
ERR_PLAN_HAS_DEPENDENCIES = (
    'Prima di eliminare il piano, elimina le martellate e i prelievi '
    'associati alle sue voci.'
)
ERR_PLAN_NOT_FOUND = 'Piano non trovato.'
ERR_CSV_WHOLE_REGION_REQUIRES_FLAG = (
    'Riga {}: voce a livello di compresa (Particella = "{}"): la colonna '
    'Note deve contenere "Catastrofato" o "Fitosanitario".'
)
ERR_PLAN_ITEM_REGION_REQUIRED = (
    'Compresa obbligatoria.'
)
ERR_PLAN_ITEM_REGION_REQUIRES_FLAG = (
    'Le voci a livello di compresa (senza particella) richiedono il '
    'flag "catastrofato" o "fitosanitario".'
)
ERR_CSV_PLAN_ITEM_REGION_REQUIRES_FLAG = (
    'Riga {}: una voce a livello di compresa richiede il flag '
    'Danneggiato o Fitosanitario.'
)
ERR_PLAN_ITEM_NOT_FOUND = 'Voce di piano non trovata.'
ERR_PLAN_ITEM_HAS_DEPS = (
    'Prima di eliminare la voce, elimina le martellate e i prelievi '
    'associati.'
)
ERR_PLAN_ITEM_LINKED_HARVESTS_INVARIANT = (
    'La voce ha prelievi associati: compresa, particella e flag non possono '
    'essere modificati.'
)
ERR_PLAN_ITEM_MARKS_OUTSIDE_TARGET = (
    'La nuova compresa o particella escluderebbe alberi già martellati '
    'per questo intervento.'
)
ERR_PLAN_ITEM_VOLUME_NEGATIVE = 'Il volume previsto (m³) deve essere positivo.'
ERR_PLAN_ITEM_AREA_NEGATIVE = 'La superficie deve essere positiva.'
ERR_TRANSITION_INVALID_STATE = (
    'Transizione non consentita dallo stato attuale.'
)
ERR_TRANSITION_DATE_REQUIRED = 'Data della transizione obbligatoria.'
ERR_OPENING_NOT_FOUND = 'Apertura cantiere non trovata per questo intervento.'
ERR_OPENING_NOTE_INVALID = 'La nota di apertura deve contenere al massimo 255 caratteri.'
ERR_CSV_NO_FILES = (
    'Nessun file CSV caricato. Allega almeno un file (fustaia o ceduo).'
)
ERR_CSV_PARCEL_NOT_FOUND = 'Riga {}: particella non trovata ({} / {}).'
ERR_CSV_PLAN_NOT_FOUND   = 'Riga {}: piano non trovato ({}).'
ERR_CSV_REGION_NOT_FOUND = 'Riga {}: compresa non trovata ({}).'
ERR_CSV_SPECIES_NOT_FOUND = 'Riga {}: specie non trovata ({}).'
ERR_CSV_FUNCTION_INVALID = (
    'Riga {}: funzione di regressione non supportata ({}).'
)
ERR_CSV_DUPLICATE_PARAM = 'Riga {}: coppia compresa/genere duplicata ({} / {}).'
ERR_REGION_XOR_PARCEL = 'Indicare esattamente una particella o una compresa.'
ERR_HARVEST_REGION_XOR_PARCEL = ERR_REGION_XOR_PARCEL
ERR_STATE_REGRESSION = 'Lo stato non può regredire: {} → {}.'
ERR_CANTIERE_REQUIRED = (
    'Selezionare un cantiere aperto.'
)
ERR_CANTIERE_STATE_INVALID = (
    'Il cantiere selezionato non è in stato "aperto" o "in prelievo".'
)
ERR_PARCEL_REQUIRED_FOR_REGION_WIDE = (
    'Cantiere a livello di compresa: specificare la particella.'
)
ERR_PARCEL_NOT_IN_REGION = (
    'La particella selezionata non appartiene alla compresa del cantiere.'
)
ERR_AREA_IN_USE = (
    'Area di saggio già usata in un campione: non può essere eliminata.'
)
ERR_GRID_IN_USE = (
    'La griglia è usata da uno o più rilevamenti: eliminarli prima.'
)
ERR_CSV_FILE_REQUIRED = 'File CSV obbligatorio.'
ERR_CSV_NOT_UTF8 = 'Il file deve essere codificato in UTF-8.'
ERR_CSV_INVALID = 'File CSV non valido.'
ERR_CSV_EMPTY = 'Il file CSV è vuoto.'
ERR_CSV_MISSING_COLS = 'Colonne CSV mancanti: {}.'
ERR_CSV_ROW_AREA = 'Riga {}: area di saggio non trovata ({} / {} / {}).'
ERR_CSV_ROW_SPECIES = 'Riga {}: specie sconosciuta: {}.'
ERR_CSV_ROW_INVALID = 'Riga {}: {}.'
ERR_CSV_FIELD = '{}: {}'
CSV_LABEL_DIAMETER = 'Diametro (D, cm)'
CSV_LABEL_HEIGHT = 'Altezza (h, m)'
CSV_RULE_REQUIRED = 'valore obbligatorio mancante'
CSV_RULE_INTEGER = 'deve essere un numero intero entro i limiti consentiti'
CSV_RULE_POSITIVE_INTEGER = 'deve essere un numero intero positivo entro i limiti consentiti'
CSV_RULE_NUMBER = 'deve essere un numero finito'
CSV_RULE_POSITIVE_NUMBER = 'deve essere un numero positivo'
CSV_RULE_BOOLEAN = 'usa sì/no, true/false oppure 1/0'
CSV_RULE_DATE = 'data non valida (usa AAAA-MM-GG)'
CSV_RULE_RANGE = 'deve essere compreso tra {} e {}'
CSV_RULE_MINIMUM = 'deve essere maggiore o uguale a {}'
CSV_RULE_MAXIMUM = 'deve essere minore o uguale a {}'
CSV_RULE_STORAGE = 'valore troppo grande per essere memorizzato'
CSV_RULE_COORDINATE_PAIR = 'latitudine e longitudine devono essere presenti insieme'
ERR_CSV_PRESERVED_NUMBER_DUPLICATE = 'Riga {}: numero PAI {} già presente nello stesso campione e particella.'
CSV_RULE_PRESERVED_NUMBER = 'un numero PAI richiede PAI=true'
ERR_CSV_VALUE_REQUIRED = 'Riga {}: valore obbligatorio mancante nella colonna {}.'
ERR_CSV_DUPLICATE_KEY  = 'Riga {}: chiave duplicata nella colonna {} ({}).'
ERR_CSV_ECLASS_NOT_FOUND = 'Riga {}: comparto non trovato ({}).'
ERR_CSV_GRID_NOT_FOUND   = 'Riga {}: griglia non trovata ({}).'
ERR_BOOTSTRAP_REQUIRED_FILE  = 'File obbligatorio mancante: {}.'
ERR_BOOTSTRAP_NOT_EMPTY      = ('Istanza non vuota (popolati: {}); il bootstrap '
                               'carica solo in un’istanza vuota.')
ERR_BOOTSTRAP_SCHEMA         = (
    'Schema database non coerente o non inizializzato ({}). '
    'Esegui migrate su un database integro; se migrate non applica nulla, '
    'rimuovi data/db.sqlite3* e riprova.'
)
ERR_BOOTSTRAP_UNKNOWN_GRID   = 'File {}: griglia non trovata ({}).'
ERR_BOOTSTRAP_UNKNOWN_SURVEY = 'File {}: rilevamento non trovato ({}).'
ERR_BOOTSTRAP_FAILED         = '{} errore/i durante il bootstrap; nulla è stato caricato.'
BOOTSTRAP_OPTIONAL_SKIPPED   = 'assente (opzionale, saltato)'
BOOTSTRAP_DEFAULT_SEEDED     = 'assente (caricati valori predefiniti)'
BOOTSTRAP_CHECK_NOTICE       = '--check: nessuna modifica è stata salvata.'
BOOTSTRAP_DONE               = 'Bootstrap completato.'
BOOTSTRAP_LOADED             = '{} caricati'    # report line: rows loaded
BOOTSTRAP_ABSENT             = '—'              # report line: file not present
BOOTSTRAP_INTERNAL           = '(bootstrap)'    # synthetic report row for an unexpected error
ERR_CSV_SURVEY_REQUIRED = 'Seleziona prima un rilevamento.'
ERR_CSV_GRID_REQUIRED = 'Seleziona prima una griglia di destinazione.'
ERR_MIN_N_INVALID = 'N minimo deve essere un intero positivo.'
ERR_HYPSO_SURVEYS_REQUIRED = 'Seleziona almeno un rilevamento.'
ERR_CSV_ROW_AREA_DUPLICATE = (
    'Riga {}: area ({} / {} / {}) già presente nella griglia.'
)
ERR_CSV_ROW_SAMPLE_DATE_CONFLICT = (
    'Riga {}: data diversa per area di saggio già presente nel rilevamento '
    '({} / {} / {}; data già registrata: {}).'
)
ERR_CSV_ROW_FREE_SAMPLE_DATE_CONFLICT = (
    'Riga {}: data diversa nello stesso campione del rilevamento libero '
    '(data già registrata: {}).'
)
ERR_CSV_ROW_PAI_SPECIES_CONFLICT = (
    'Riga {}: specie diversa per albero PAI già presente '
    '({} / {} / {}; specie già registrata: {}).'
)
ERR_PAI_SPECIES_CONFLICT = (
    'Specie diversa per albero PAI già presente '
    '({} / {} / {}; specie già registrata: {}).'
)
ERR_PAI_TREE_IDENTITY_CONFLICT = 'Numero PAI già associato a un altro albero.'
ERR_CSV_ROW_TREE_NUMBER_DUPLICATE = (
    'Riga {}: numero albero {} / pollone {} già presente nel campione.'
)
WARN_IMPORT_H_NOT_MEASURED = 'Riga {}: altezza non misurata.'
WARN_IMPORT_PARCEL_MISMATCH = (
    'Riga {}: la posizione GPS cade in {}; la riga indica {}.'
)

ERR_SAMPLE_DATE_CONFLICT = (
    'Data diversa per area di saggio già presente nel rilevamento '
    '({} / {} / {}; data già registrata: {}).'
)
ERR_CSV_DATE_REQUIRED = (
    'Il file CSV non ha una colonna "Data": indicare una data predefinita.'
)
ERR_MARK_SPECIES_REQUIRED = 'Specie obbligatoria.'
ERR_MARK_D_REQUIRED = 'D obbligatorio (intero > 0).'
ERR_MARK_H_REQUIRED = 'h obbligatoria (> 0).'
ERR_MARK_GROUP_INVALID = 'Gruppo deve essere vuoto o una lettera da A a Z.'
ERR_MARK_NUMBER_INVALID = 'Numero deve essere vuoto o un intero > 0.'
ERR_MARK_NUMBER_DUPLICATE = 'Numero {} già utilizzato in questa martellata.'
ERR_MARK_OPERATOR_REQUIRED = 'Operatore obbligatorio.'
ERR_MARK_VOLUME_NEGATIVE = 'Il volume non può essere negativo.'
ERR_MARK_MASS_NEGATIVE = 'La massa non può essere negativa.'
ERR_MARK_ITEM_CLOSED = 'Il cantiere è chiuso: aggiunta non consentita.'
ERR_MARK_ITEM_MISMATCH = 'La martellata non appartiene al cantiere selezionato.'
ERR_MARK_PARCEL_REQUIRED = 'Particella obbligatoria per interventi a livello di compresa.'
ERR_MARK_PARCEL_NOT_IN_REGION = (
    'La particella non appartiene alla compresa dell\'intervento.'
)
ERR_MARK_PARCEL_NOT_IN_TARGET = (
    'La particella non appartiene alla destinazione dell\'intervento.'
)
ERR_MARK_ROW_TARGET_MISMATCH = (
    'Riga {}: particella fuori dalla destinazione selezionata.'
)
ERR_TREE_DENDROMETRY_ROW_IDS = 'Selezione alberi non valida.'
ERR_BOSCO_AREA_INVALID = 'Inserisci una superficie valida maggiore di zero.'
ERR_BOSCO_GOVERNANCE_REQUIRED = 'Governo obbligatorio.'
ERR_BOSCO_GOVERNANCE_INVALID = 'Governo non valido.'
ERR_BOSCO_INTEGER_REQUIRED = '{} deve essere un numero intero.'
ERR_BOSCO_TEXT_TOO_LONG = '{} troppo lunga.'
ERR_BOSCO_ALTITUDE_RANGE = 'Altitudine minima maggiore della massima.'
ERR_BOSCO_COPPICE_METADATA_REQUIRED = '{} obbligatorio per ceduo.'
ERR_BOSCO_SPECIES_REQUIRED = 'Specie obbligatoria.'
ERR_BOSCO_PARCEL_REQUIRED = 'Particella obbligatoria.'
ERR_BOSCO_YEAR_REQUIRED = 'Anno obbligatorio.'
ERR_BOSCO_NUMBER_REQUIRED = 'Numero obbligatorio.'
ERR_BOSCO_PAI_NUMBER_DUPLICATE = 'Numero già presente per questa particella.'
ERR_BOSCO_POSITIVE_INTEGER_REQUIRED = '{} deve essere un numero intero > 0.'
ERR_BOSCO_LAT_LON_REQUIRED = 'Lat e Lon obbligatorie.'
ERR_BOSCO_OBSERVATION_TEXT_REQUIRED = 'Descrizione obbligatoria.'
ERR_BOSCO_OBSERVATION_REGION_REQUIRED = 'Compresa obbligatoria.'
ERR_BOSCO_OBSERVATION_PHOTO_UNSUPPORTED = 'Foto non supportata: {}.'
ERR_BOSCO_OBSERVATION_PHOTO_DUPLICATE = 'Foto duplicata: {}.'
ERR_BOSCO_OBSERVATION_CATEGORIES_REQUIRED = 'Selezionare almeno una categoria.'
ERR_BOSCO_OBSERVATION_CATEGORIES_INVALID = 'Categorie non valide.'
ERR_BOSCO_OBSERVATION_PHOTOS_INVALID = 'Foto non valide.'
LABEL_BOSCO_AVE_AGE = 'Età media'
LABEL_BOSCO_VEG_DESC = 'Descrizione vegetazione'
LABEL_BOSCO_GEO_DESC = 'Descrizione geologia'
LABEL_BOSCO_CUTTING_PLAN = 'Piano dei tagli'
LABEL_BOSCO_HARVEST_MECHANISM = 'Sistema di esbosco'
LABEL_BOSCO_ALTITUDE_MIN = 'Altitudine minima'
LABEL_BOSCO_ALTITUDE_MAX = 'Altitudine massima'
LABEL_BOSCO_GRADE = 'Pendenza'
LABEL_VALUES_PER_HA = 'Valori per ettaro'
BOSCO_OBSERVATION_NEW_TITLE = 'Nuova osservazione'
BOSCO_OBSERVATION_EDIT_TITLE = 'Modifica osservazione'
BOSCO_OBSERVATION_PHOTO_ADD = '+ Aggiungi'
BOSCO_OBSERVATION_PHOTO_REMOVE = 'Rimuovi foto'

# ---------------------------------------------------------------------------
# CSV column headers.  These are simultaneously the wire-format identifiers
# the importer matches against AND the user-facing copy in the import help
# text.  Both sides reference these constants so they cannot drift.
# ---------------------------------------------------------------------------

CSV_COL_REGION        = 'Compresa'
CSV_COL_PARCEL        = 'Particella'
CSV_COL_SAMPLE_AREA   = 'Area saggio'
CSV_COL_LON           = 'Lon'
CSV_COL_LAT           = 'Lat'
CSV_COL_ALT           = 'Quota'
CSV_COL_RADIUS        = 'Raggio'
CSV_COL_TREE          = 'Albero'
CSV_COL_SAMPLE_GROUP = 'Campione'
CSV_COL_COPPICE_SHOOT = 'Pollone'
CSV_COL_COPPICE_STD   = 'Matricina'
CSV_COL_D_CM          = 'D_cm'
CSV_COL_H_M           = 'H_m'
CSV_COL_L10_MM        = 'L10_mm'
CSV_COL_PRESSLER       = 'Pressler'
CSV_COL_SPECIES       = 'Genere'
CSV_COL_HIGHFOREST       = 'Fustaia'
CSV_COL_DATA          = 'Data'
CSV_COL_ESTIMATED_BIRTH_YEAR = 'Anno di nascita stimato'
CSV_COL_PRESERVED     = 'PAI'
CSV_COL_PRESERVED_NUMBER = 'Numero PAI'

# --- Reference-table CSV headers (bootstrap: regions/eclasses/crews/
# species/products).  Paired with COL_* display labels where one exists;
# the CSV_COL_* form is the canonical import/export header.
CSV_COL_COPPICE     = 'Ceduo'               # Eclass.coppice (bool)
CSV_COL_MIN_VOLUME  = 'Volume minimo (m³)'  # Eclass.min_harvest_volume
CSV_COL_ACTIVE      = 'Attivo'              # Crew/Species.active (bool); paired with COL_ACTIVE
CSV_COL_LATIN       = 'Nome latino'         # Species.latin_name; paired with COL_LATIN_NAME
CSV_COL_DENSITY     = 'Densità (q/m³)'      # Species.density; paired with COL_DENSITY
CSV_COL_MINOR       = 'Minore'              # Species.minor (bool); paired with COL_MINOR
CSV_COL_SORT_ORDER  = 'Ordine'

# --- Named-container CSV headers (bootstrap: sample_grids/surveys/harvest_plans).
CSV_COL_GRID         = 'Griglia'       # SampleGrid.name / Survey grid FK; paired with COL_GRID
CSV_COL_SURVEY       = 'Rilevamento'   # Survey.name; paired with COL_SURVEY
CSV_COL_DESCRIPTION  = 'Descrizione'   # description; paired with COL_DESCRIPTION
CSV_COL_PLAN         = 'Piano'         # HarvestPlan.name
CSV_COL_YEAR_START   = 'Anno inizio'   # HarvestPlan.year_start; paired with COL_YEAR_START
CSV_COL_YEAR_END     = 'Anno fine'     # HarvestPlan.year_end; paired with COL_YEAR_END

# CSV column headers used by bootstrap, imports, and exports.  Where a
# column also appears in a digest, the names are paired (`CSV_COL_X` /
# `COL_X`); the values may match (same Italian token used in both
# contexts) or differ (e.g. `Altitudine min` in the CSV vs
# `Alt. min. (m)` in the digest column).
CSV_COL_CLASS          = 'Comparto'
CSV_COL_GOVERNANCE     = 'Governo'
CSV_COL_CREW           = 'Squadra'           # paired with COL_CREW
CSV_COL_PRODUCT        = 'Tipo'              # paired with COL_PRODUCT
CSV_COL_NOTE           = 'Note'              # paired with COL_NOTE
CSV_COL_QUINTALS       = 'Q.li'              # paired with COL_QUINTALS
CSV_COL_VOLUME_M3      = 'Volume (m³)'        # paired with COL_VOLUME_M3
CSV_COL_HARVEST_PLAN_ITEM_ID = 'ID cantiere'
CSV_COL_VDP            = 'VDP'               # paired with COL_VDP
CSV_COL_PROT           = 'Prot.'             # paired with COL_PROT (note '.')
CSV_COL_EXTRA_NOTE     = 'Altre note'        # paired with COL_EXTRA_NOTE
CSV_COL_AREA_HA        = 'Area (ha)'         # paired with COL_AREA_HA
CSV_COL_AVE_AGE        = 'Età media'         # paired with COL_AVE_AGE
CSV_COL_LOCATION       = 'Località'          # paired with COL_LOCATION
CSV_COL_ASPECT         = 'Esposizione'       # paired with COL_ASPECT
CSV_COL_GRADE_PCT      = 'Pendenza %'        # paired with COL_GRADE_PCT
CSV_COL_VEG_DESC       = 'Soprassuolo'       # vegetation description
CSV_COL_GEO_DESC       = 'Stazione'          # geological station
CSV_COL_CUTTING_PLAN   = 'Piano del taglio'
CSV_COL_HARVEST_MECHANISM = 'Sistema di esbosco'
CSV_COL_INTERVAL       = 'Intervallo'
CSV_COL_STANDARDS      = 'Matricine'
CSV_COL_ALT_MIN        = 'Altitudine min'    # paired with COL_ALT_MIN
CSV_COL_ALT_MAX        = 'Altitudine max'    # paired with COL_ALT_MAX
CSV_COL_D_CM_LEGACY    = 'D(cm)'
CSV_COL_H_M_LEGACY     = 'h(m)'
CSV_COL_L10_MM_LEGACY  = 'L10(mm)'
CSV_COL_N_LEGACY       = 'n'

# Piano di taglio CSV column headers.  These match the output of
# `pdg-2026/pdg.py --formato csv` for the three calendar files
# (`piano.csv`, `ceduo.csv`, `equazioni_ipsometro.csv`).
# The regression CSV uses lowercase `compresa` / `genere`; case
# normalisation is the parser's responsibility, so we don't define
# duplicate lowercase variants of the capitalized headers.
CSV_COL_YEAR         = 'Anno'                        # scheduled-cut year
CSV_COL_HARVEST_M3   = 'Prelievo (m³)'               # fustaia volume_planned_m3
CSV_COL_SURFACE_HA   = 'Superficie intervento (ha)'  # ceduo intervention_area_ha
CSV_COL_PERIOD_Y     = 'Turno (a)'                   # coppice rotation, years
CSV_COL_FUNCTION     = 'funzione'                    # regression function (`ln`)
CSV_COL_A            = 'a'                           # regression coefficient
CSV_COL_B            = 'b'                           # regression coefficient
CSV_COL_R2           = 'r2'                          # coefficient of determination
CSV_COL_N_REGRESSION = 'n'                           # sample count for regression fit

# Ipso CSV column headers (tree-mark import; format produced by the
# Abies-served Ipso PWA).
CSV_COL_DAMAGED    = 'Catastrofata'     # session-level flag (ignored row-wise)
CSV_COL_NUMBER     = 'Numero'           # operator-assigned tree number

# --- Harvest CSV column headers (harvests.csv import / export).
CSV_COL_HARVEST_DAMAGED   = 'Danneggiato'    # Harvest.damaged flag
CSV_COL_HARVEST_UNHEALTHY = 'Fitosanitario'  # Harvest.unhealthy flag
CSV_COL_HARVEST_PSR       = 'PSR'            # Harvest.psr flag
CSV_COL_SPECIES_PREFIX    = 'Specie:'        # dynamic species-percentage column prefix
CSV_COL_TRACTOR_PREFIX    = 'Trattore:'      # dynamic tractor-percentage column prefix

# --- Tractor CSV column headers (tractors.csv bootstrap).
CSV_COL_TRACTOR_NAME  = 'Trattore'    # Tractor.name
CSV_COL_MANUFACTURER  = 'Produttore'  # Tractor.manufacturer
CSV_COL_MODEL         = 'Modello'     # Tractor.model
# CSV_COL_YEAR ('Anno') already defined above — reused for Tractor.year.

# --- Ipso / tree-mark CSV column headers (tree-mark import extension).
CSV_COL_H_MEASURED = 'H_measured'       # 1 if operator typed h, 0 if auto-h
CSV_COL_ACC_M      = 'Acc_m'            # GPS accuracy in metres
CSV_COL_OPERATOR   = 'Operatore'        # operator name

# --- Harvest-CSV-specific error messages.
ERR_CSV_UNKNOWN_SPECIES_COL  = 'Intestazione CSV: specie sconosciuta nella colonna dinamica ({}).'
ERR_CSV_UNKNOWN_TRACTOR_COL  = 'Intestazione CSV: trattore sconosciuto nella colonna dinamica ({}).'
ERR_CSV_DUPLICATE_DYN_COL    = 'Intestazione CSV: colonna dinamica duplicata ({}).'
ERR_CSV_SPECIES_PCT_SUM      = 'Riga {}: la somma delle percentuali delle specie deve essere 100 (trovato {}).'
ERR_CSV_TRACTOR_PCT_SUM      = 'Riga {}: la somma delle percentuali dei trattori deve essere 0 o 100 (trovato {}).'
ERR_CSV_HARVEST_LOCATION     = 'Riga {}: compresa o particella non trovata ({}).'
ERR_CSV_HARVEST_PLAN_ITEM     = 'Riga {}: cantiere sconosciuto o incompatibile ({}).'
ERR_CSV_UNKNOWN_CREW         = 'Riga {}: squadra sconosciuta ({}).'
ERR_CSV_UNKNOWN_PRODUCT      = 'Riga {}: tipo di prodotto sconosciuto ({}).'
ERR_CSV_COPPICE_FIELD_REQUIRED = 'Riga {}: {} obbligatorio per ceduo.'
ERR_CSV_HIGHFOREST_COPPICE_FIELD = 'Riga {}: {} deve essere vuoto per fustaia.'

# ---------------------------------------------------------------------------
# Digest column headers (display labels in JSON `columns` arrays).
# Where a column has a CSV counterpart with a different display form
# (e.g. CSV `D_cm` vs digest `D (cm)`) the names are paired
# (`CSV_COL_D_CM` / `COL_D_CM`).  Where the display value equals the
# CSV value (e.g. `Lat`, `Pollone`), both constants exist with the same
# value for symmetric usage at call sites.
# ---------------------------------------------------------------------------

COL_REGION          = 'Compresa'       # domain term for a forest region; paired with CSV_COL_REGION
COL_REGIONS         = 'Comprese'       # plural/aggregate label, distinct from one row's COL_REGION
COL_ALT             = 'Alt. (m)'       # display label; CSV accepts legacy CSV_COL_ALT
COL_RADIUS          = 'Raggio (m)'     # display label; CSV accepts legacy CSV_COL_RADIUS
COL_NAME            = 'Nome'           # paired with LABEL_NAME (HTML form)
COL_LATIN_NAME      = 'Nome latino'
COL_DENSITY         = 'Densità (q/m³)'
COL_CLASS           = 'Classe'           # parcel eclass
COL_GOVERNANCE      = 'Governo'
COL_AREA_HA         = 'Area (ha)'
COL_AREA_CAD_HA     = 'Area cat. (ha)'
COL_AVE_AGE         = 'Età media (a)'
COL_LOCATION        = 'Località'
COL_ALT_MIN         = 'Alt. min. (m)'
COL_ALT_MAX         = 'Alt. max. (m)'
COL_ASPECT          = 'Esposizione'
COL_GRADE_PCT       = 'Pendenza (%)'
COL_DESC_VEG        = 'Soprassuolo'
COL_DESC_GEO        = 'Stazione'
COL_CUTTING_PLAN    = 'Piano dei tagli'
COL_HARVEST_MECHANISM = 'Sistema di esbosco'
COL_STUMPS_PER_HA    = 'Ceppaie / ha'
COL_INTERVENTION_INTERVAL = 'Intervallo interventi'
COL_STANDARDS_PER_HA = 'Matricine / ha'
COL_SORT_ORDER      = 'Sort order'       # internal English; not localized
COL_DIAM_CLASS_CM   = 'Classe diam. (cm)'
COL_BASAL_AREA_M2   = 'Area bas. (m²)'
COL_AVG_H_M         = 'Altezza media (m)'
COL_INCREMENT_PCT   = 'Incremento %'
COL_YEAR            = 'Anno'
COL_ESTIMATED_BIRTH_YEAR = 'Anno di nascita stimato'
COL_DESCRIPTION     = 'Descrizione'
COL_N_AREAS         = 'N. aree'
COL_N_SURVEYS       = 'N. rilevamenti'
COL_LAST_UPDATE     = 'Ultimo aggiornamento'
COL_GRID            = 'Griglia'
COL_HARVEST_PLAN    = 'Piano di taglio'
COL_N_AREAS_VISITED = 'N. aree visitate'
COL_N_AREAS_TOTAL   = 'N. aree totali'
COL_DATE_FIRST      = 'Data primo'
COL_DATE_LAST       = 'Data ultimo'
COL_NUMBER          = 'Numero'
COL_GROUP           = 'Gruppo'
COL_LAT             = 'Lat'              # paired with CSV_COL_LAT
COL_LON             = 'Lon'              # paired with CSV_COL_LON
COL_ACC_M           = 'Acc. (m)'         # display label; CSV uses CSV_COL_ACC_M
COL_SURVEY          = 'Rilevamento'
COL_SAMPLE_AREA     = 'Area di saggio'
COL_SAMPLE_AREA_HA  = 'Area saggi (ha)'
COL_N_TREES         = 'N. alberi'
COL_SAMPLE_DATE     = 'Data campione'
COL_AREA_NUM        = 'N. area'
COL_TREE_NUM        = 'N. albero'
COL_SPECIES         = 'Specie'
COL_COPPICE_SHOOT   = 'Pollone'          # domain/CSV term for coppice shoot number
COL_COPPICE_STD     = 'Matricina'        # domain/CSV term for coppice standard flag
COL_PRESERVED       = 'PAI'              # paired with CSV_COL_PRESERVED
COL_D_CM            = 'D (cm)'           # paired with CSV_COL_D_CM
COL_H_M             = 'h (m)'            # paired with CSV_COL_H_M
LABEL_D_CM          = 'Diam (cm)'
LABEL_H_M           = 'Alt (m)'
COL_L10_MM          = 'L10 (mm)'         # paired with CSV_COL_L10_MM
COL_PRESSLER        = 'Pressler'         # paired with CSV_COL_PRESSLER
COL_V_M3            = 'V (m³)'           # short form (sampled-trees digest)
COL_MASS_Q          = 'm (q)'

# Piano di taglio digest columns (calendar + martellate tables).
COL_YEAR_PLANNED         = 'Anno previsto'
COL_YEAR_ACTUAL          = 'Anno effettivo'
COL_TYPE                 = 'Tipo'                       # alto fusto / ceduo
COL_STATE                = 'Stato'
COL_VOLUME_PLANNED       = 'Volume previsto (m³)'
COL_VOLUME_MARKED        = 'Volume martellato (m³)'
COL_VOLUME_ACTUAL        = 'Volume effettivo (m³)'
COL_INTERVENTION_AREA_HA = 'Superficie intervento (ha)'  # paired with CSV_COL_SURFACE_HA
COL_PARCEL_AREA_HA       = 'Superficie totale (ha)'      # paired with CSV_COL_SURFACE_TOT_HA
COL_PERIOD_Y             = 'Turno (a)'                   # paired with CSV_COL_PERIOD_Y
COL_OPERATOR             = 'Operatore'                   # paired with CSV_COL_OPERATOR
COL_H_MEASURED           = 'h misurata'                  # display label; bool rendered yes/no

# Type-of-intervention display labels for COL_TYPE values
TYPE_HIGHFOREST = 'Fustaia'
TYPE_COPPICE   = 'Ceduo'

# Stand-in displayed in the Particella column for region-wide
# HarvestPlanItem rows (region set, parcel NULL).
LABEL_ALL_PARCELS = '(tutti)'  # form pulldown placeholder for region-wide
LABEL_OPENED_ON = 'Aperto il {}'
LABEL_WORKSITE_OPENED = 'Apertura cantiere'
# Canonical Particella value for region-wide items in CSV import/export
# (round-trip marker) and in the calendar table display.  Single short
# character chosen for narrow columns; localizable.
PARCEL_WHOLE_REGION_MARK = 'X'

# CSV and zip-archive filenames. Italian by default; localizable so a future
# language gets distinct names.
CSV_FILE_HIGHFOREST = 'fustaia.csv'
CSV_FILE_COPPICE    = 'ceduo.csv'
CSV_FILE_REGRESSION = 'equazioni_ipsometro.csv'
CSV_FILE_DENDROMETRY_TREE_COUNT = 'numero_alberi.csv'
CSV_FILE_DENDROMETRY_VOLUME = 'volume_m3.csv'
CSV_FILE_DENDROMETRY_BASAL_AREA = 'area_basimetrica_m2.csv'
CSV_DIR_DENDROMETRY_PARCEL = 'particella_{}'
ZIP_FILE_MARK_DENDROMETRY = 'riassunto_dendrometrico_{}.zip'
ZIP_FILE_SURVEY_DENDROMETRY = 'riassunto_dendrometrico_rilevamento_{}.zip'

# Canonical bootstrap data-dir filenames (reference/container files derive their
# name from the RefTable stem; these are the bespoke + deferred files).
CSV_FILE_PARCELS            = 'particelle.csv'
CSV_FILE_SURVEYS            = 'surveys.csv'
CSV_FILE_SAMPLE_AREAS       = 'sample_areas.csv'
CSV_FILE_SAMPLED_TREES      = 'sampled-trees.csv'
CSV_FILE_TREE_MARKS         = 'martellate_{}.csv'
CSV_FILE_GRID_AREAS         = 'aree-saggio.csv'
CSV_FILE_SURVEY_TREES       = 'alberi-rilevamento.csv'
CSV_FILE_HYPSO              = 'hypso_params.csv'
CSV_FILE_PRESERVED_TREES    = 'preserved-trees.csv'
CSV_FILE_HARVEST_PLAN_ITEMS = 'harvest_plan_items.csv'
CSV_FILE_HARVESTS           = 'harvests.csv'

# Harvest-plan digest columns.
COL_YEAR_START = 'Anno inizio'
COL_YEAR_END   = 'Anno fine'

# Tree-height-regression digest columns.  Single-letter coefficient
# names match the CSV header form.
COL_FUNCTION     = 'funzione'
COL_A            = 'a'
COL_B            = 'b'
COL_R2           = 'r²'
COL_N_REGRESSION = 'n'

# Prelievi: link to the HarvestPlanItem this harvest is part of.
COL_WORKSITE = 'Cantiere'

# ---------------------------------------------------------------------------
# App verbose names
# ---------------------------------------------------------------------------

APP_BASE = 'Base'
APP_PRELIEVI = 'Prelievi'

# Shared chart labels.
CHART_TOTAL = 'Totale'
CHART_TOTAL_OPTION = '(Totale)'
CHART_OTHER = 'Altro'
SECTION_DENDROMETRIC_SUMMARY = 'Riassunto dendrometrico'
BOSCO_TREE_COUNT = 'Numero alberi'
BOSCO_OPEN_REGION_SUMMARY = 'Riepilogo compresa'
BOSCO_YIELD_ALL_PARCELS = 'Tutte le particelle'
BOSCO_YIELD_COPPICE = 'Solo ceduo'
BOSCO_YIELD_HIGHFOREST = 'Solo fustaia'
BOSCO_YIELD_FROM_YEAR = 'Dall’anno'
BOSCO_YIELD_TO_YEAR = 'All’anno'
BOSCO_YIELD_DETAIL = 'Dettaglio del calcolo'
BOSCO_YIELD_METHOD = (
    'Sono esclusi i prelievi senza particella e quelli catastrofati o fitosanitari. '
    'Il rendimento si ottiene dividendo il volume per gli ettari conteggiati. '
    'Nella tabella, i cantieri aperti più di un anno consecutivo sono conteggiati una volta, '
    'nell’anno del primo prelievo. Il grafico invece illustra i volumi secondo le date '
    'dei singoli prelievi.'
)
DENDROMETRY_VOLUME = 'Volume'
DENDROMETRY_BASAL_AREA = 'Area basimetrica'

# Prelievi page sections/charts.
PRELIEVI_SECTION_SUMMARY = 'Riassunto'
PRELIEVI_SECTION_CALENDAR = 'Calendario'
PRELIEVI_SECTION_HARVESTS = 'Interventi'
PRELIEVI_CHART_BY_YEAR = 'Per Anno'
PRELIEVI_CHART_BY_PARCEL = 'Per Particella'
PRELIEVI_CHART_MONTHS = 'Per mese'
PRELIEVI_RESET_FILTERS = 'Azzera filtri'
APP_SQUADRE = 'Squadre'
APP_BOSCO = 'Bosco'
APP_CAMPIONAMENTI = 'Rilevamenti'
APP_PIANO_DI_TAGLIO = 'Piano di taglio'
APP_CONTROLLO = 'Controllo'
APP_IMPOSTAZIONI = 'Impostazioni'

# ---------------------------------------------------------------------------
# Model verbose names (singular, plural)
# ---------------------------------------------------------------------------

USER = 'utente'
USERS = 'utenti'

REGION = 'compresa'
REGION_REVISION = 'revisione di una compresa'
REGION_REVISIONS = 'revisioni delle comprese'
REGIONS = 'comprese'

ECLASS = 'classe economica'
ECLASSES = 'classi economiche'
ECLASS_REVISION = 'revisione di una classe economica'
ECLASS_REVISIONS = 'revisioni delle classi economiche'
ERR_ECLASS_NAME_DUPLICATE = 'Esiste già una classe economica con questo nome.'
ECLASS_COPPICE_IN_USE = 'Questa classe è assegnata a una o più particelle. Non puoi modificare il valore «Ceduo».'
ECLASS_DELETE_IN_USE = 'Questa classe è assegnata a una o più particelle. Non puoi eliminarla.'
OBSERVATION_CATEGORY_IN_USE = 'Questa categoria è assegnata a osservazioni. Puoi disattivarla, ma per eliminarla devi prima rimuoverla dalle osservazioni.'
OBSERVATION_CATEGORY_PENDING = 'Questa categoria è usata in un caricamento Ipso in attesa di importazione. Puoi disattivarla per le nuove osservazioni.'
OBSERVATION_CATEGORY_UNVERIFIED = 'Impossibile verificare le categorie di un caricamento Ipso in attesa. Controlla il caricamento prima di eliminare la categoria.'
ROAD_TYPE_IN_USE = 'Questo tipo è assegnato a strade o sentieri. Puoi disattivarlo per i nuovi tracciati.'

CREW = 'squadra'
CREWS = 'squadre'

TRACTOR = 'trattore'
TRACTORS = 'trattori'

SPECIES = 'specie'
SPECIES_PLURAL = 'specie'

# Default species names for new-tree entry, matched against
# Species.common_name (case-insensitive).  Picked on the fustaia /
# ceduo parcel type so the operator's most likely tree is preselected.
SPECIES_DEFAULT_HIGHFOREST = 'abete'
SPECIES_DEFAULT_COPPICE = 'castagno'

PRODUCT = 'tipo di prodotto'
PRODUCTS = 'tipi di prodotto'
OBSERVATION_CATEGORY = 'categoria di osservazioni'
OBSERVATION_CATEGORIES = 'categorie di osservazioni'
ROAD_TYPE = 'tipo di viabilità'
MAP_FEATURE = 'elemento cartografico'
MAP_FEATURES = 'elementi cartografici'
MAP_FEATURE_REVISION = 'revisione di un elemento cartografico'
MAP_FEATURE_REVISIONS = 'revisioni degli elementi cartografici'
COL_MAP_REVISION = 'Revisione geometria'
ROAD_TYPES = 'tipi di viabilità'
OBSERVATION = 'osservazione'
OBSERVATIONS = 'osservazioni'
OBSERVATION_CATEGORY_ASSIGNMENT = 'categoria osservazione'
OBSERVATION_CATEGORY_ASSIGNMENTS = 'categorie osservazioni'
OBSERVATION_PHOTO = 'foto osservazione'
OBSERVATION_PHOTOS = 'foto osservazioni'

HARVEST_PLAN = 'piano di gestione'
HARVEST_PLANS = 'piani di gestione'

HARVEST_DETAIL = 'prescrizione di taglio'
HARVEST_DETAILS = 'prescrizioni di taglio'

PARCEL = 'particella'
PARCELS = 'particelle'

HARVEST_PLAN_ITEM = 'voce piano di gestione'
HARVEST_PLAN_ITEMS = 'voci piano di gestione'

PARCEL_PLAN_DETAIL = 'prescrizione particella'
PARCEL_PLAN_DETAILS = 'prescrizioni particelle'

SAMPLE_GRID = 'griglia di campionamento'
SAMPLE_GRIDS = 'griglie di campionamento'

SAMPLE_AREA = 'area di saggio'
SAMPLE_AREAS = 'aree di saggio'

SURVEY = 'rilevamento'
SURVEYS = 'rilevamenti'

SAMPLE = 'campione'
SAMPLES = 'campioni'

TREE = 'albero'
TREES = 'alberi'
TREE_PRESERVED = 'pianta ad accrescimento indefinito'
TREE_PRESERVEDS = 'piante ad accrescimento indefinito'

TREE_SAMPLE = 'misurazione albero'
TREE_SAMPLES = 'misurazioni alberi'

TREE_MARK = 'albero martellato'
TREE_MARKS = 'alberi martellati'

HARVEST_TRANSITION = 'transizione cantiere'
HARVEST_TRANSITIONS = 'transizioni cantiere'

HYPSO_PARAM_SET = 'set di parametri ipsometrici'
HYPSO_PARAM_SETS = 'set di parametri ipsometrici'
HYPSO_PARAM = 'parametro ipsometrico'
HYPSO_PARAMS = 'parametri ipsometrici'
HYPSO_SOURCE_COMPUTED = 'calcolato'
HYPSO_SOURCE_IMPORTED = 'importato'
HYPSO_SOURCE_MANUAL = 'manuale'
HYPSO_SOURCE_MIXED = 'misto'
VOLUME_EQUATION = 'Equazione di volume'
VOLUME_EQUATIONS = 'Equazioni di volume'
VOLUME_UNAVAILABLE = 'Volume non calcolabile: equazione di volume mancante.'
COL_HEIGHT_EQUATIONS = 'Eq. altezza'
COL_VOLUME_EQUATION = 'Eq. volume'
ERR_EQUATION_INVALID = 'Equazione non valida: controlla coefficienti, compresa e dati della regressione.'
ERR_EQUATION_REFERENCE = 'Il riferimento di volume è mancante o circolare, oppure è ancora usato da altre specie.'
EQUATION_NONE = 'Nessuna equazione'
EQUATION_OWN = 'Coefficienti propri'
EQUATION_PROXY = 'Usa l’equazione di un’altra specie'
EQUATION_REFERENCE = 'Specie di riferimento'
EQUATION_SOURCE = 'Fonte'
EQUATION_HEIGHT_TITLE = 'Equazioni di altezza per compresa'
EQUATION_HEIGHT_PLOT = 'Diametro e altezza degli alberi usati nel calcolo'
EQUATION_PLOT_UNAVAILABLE = 'Le misure dei rilevamenti di origine non corrispondono al calcolo o non sono disponibili. Ricalcola l’equazione per visualizzare il grafico.'
EQUATION_VOLUME_TITLE = 'Equazione di volume'
EQUATION_VOLUME_FORMULA = 'V (dm³) = b0 + b1 × D² × h + b2 × D; D in cm, h in m. b2 è facoltativo.'
EQUATION_HEIGHT_FORMULA = 'h (m) = a × ln(D) + b; D in cm. N e r² sono facoltativi per equazioni manuali.'
EQUATION_ENABLED = 'Disponibile'
ERR_EQUATION_MATCH = 'Associazione mancante o ambigua: scegli la specie e la compresa corrette.'
ERR_EQUATION_DUPLICATE = 'Equazione duplicata nel file.'
ERR_EQUATION_ROW = 'Riga {}: {}'
ERR_EQUATION_PREVIEW_EXPIRED = 'Anteprima non valida o scaduta. Importa nuovamente il file.'
ERR_EQUATION_PREVIEW_STALE = 'Le impostazioni sono cambiate. Ricontrolla l’anteprima prima di confermare.'
EQUATION_INCOMING = 'Specie nel file'
EQUATION_MATCHED = 'Specie associata'
EQUATION_PREVIOUS = 'Valori attuali'
EQUATION_PROPOSED = 'Valori proposti'
EQUATION_RESULT = 'Esito'
EQUATION_UPDATE = 'Aggiorna'
EQUATION_RECHECK = 'Ricontrolla associazioni'
EQUATION_IMPORT_TITLE = 'Importa equazioni'
EQUATION_IMPORT_NOTE = 'Saranno aggiornate solo le equazioni presenti nel file. Tutte le altre rimangono invariate.'
EQUATION_IMPORT_SAVED = 'Equazioni importate.'
EQUATION_IMPORT_LABEL = 'Importa equazioni:'
EQUATION_EXPORT_LABEL = 'Esporta equazioni:'
EQUATION_KIND_HEIGHT = 'ipsometriche'
EQUATION_KIND_VOLUME = 'di volume'
EQUATION_COMPUTE_TITLE = 'Calcola equazioni di altezza'
EQUATION_COMPUTE = 'Calcola'
EQUATION_HEIGHT_PLOTS = 'Usa questi rilevamenti per i grafici altezza/diametro.'
CSV_COL_EQUATION_SOURCE = 'fonte'
CSV_COL_EQUATION_REFERENCE = 'riferimento'
CSV_FILE_VOLUME_EQUATIONS = 'equazioni_volume.csv'

# Hypsometric-parameter-set audit field labels.
COL_HYPSO_SOURCE          = 'Origine'
COL_MIN_N                 = 'N minimo'
COL_USE_FOR_HEIGHT_PLOTS  = 'Usa per grafici altezza/diametro'
COL_SUPERSEDED_AT         = 'Sostituito il'

# Harvest-plan-item state machine display labels.  Integer values are
# encoded as HarvestPlanItemState in apps/base/models.py.
STATE_PLANNED    = 'pianificato'
STATE_MARKED     = 'martellato'
STATE_OPEN       = 'cantiere aperto'
STATE_HARVESTING = 'in prelievo'
STATE_CLOSED     = 'cantiere chiuso'

# Plan-item / harvest boolean flag labels (rendered in calendar Note
# column and in the harvest table Note column).  At most two of the
# three co-occur in practice; rendered as a comma-joined string.
FLAG_DAMAGED      = 'Catastrofato'
FLAG_UNHEALTHY    = 'Fitosanitario'
FLAG_PSR          = 'PSR'
ERR_HARVEST_WORKSITE_FLAGS = 'Il prelievo deve mantenere le classificazioni del cantiere ({}).'
ERR_HARVEST_FLAGS_DATABASE_UPGRADE = (
    'Per salvare classificazioni aggiuntive, aggiorna il database di Abies.'
)

DIGEST_STATUS = 'stato digest'
DIGEST_STATUSES = 'stati digest'

USED_NONCE = 'nonce utilizzato'
USED_NONCES = 'nonce utilizzati'

SPECIES_OTHER = 'Altro'
SPECIES_OTHER_CONIFER = 'Altra conifera'
SPECIES_OTHER_BROADLEAF = 'Altra latifoglia'
SPECIES_SILVER_FIR = 'Abete'
SPECIES_SILVER_FIR_FULL = 'Abete bianco'
SPECIES_BEECH = 'Faggio'
# Common-name fallbacks for older reference CSVs without Latin names.
# Botanical genera stay locale-independent in apps.base.species.
SPECIES_CONIFER_NAMES = (
    SPECIES_SILVER_FIR, SPECIES_SILVER_FIR_FULL, 'Abete Rosso', 'Douglas', 'Larice',
    'Pino Laricio', 'Pino Marittimo', 'Pino Nero', 'Pino Strobo', 'Tasso',
)
SPECIES_BROADLEAF_NAMES = (
    'Castagno', SPECIES_BEECH, 'Acero', 'Betulla Bianca', 'Carpino', 'Cerro',
    'Farnia', 'Ciliegio', 'Leccio', 'Ontano', 'Noce', 'Pioppo Tremulo',
    'Quercia Roverella', 'Robinia', 'Sorbo', 'Tiglio',
)
ERR_BOTANICAL_TYPE_REQUIRED = 'Selezionare Conifera o Latifoglia.'
ERR_BOTANICAL_TYPE_FIXED = 'Il tipo botanico di {} non può essere modificato.'
ERR_LEGACY_SPECIES_NEW = 'Altro è una specie storica: scegliere Altra conifera o Altra latifoglia per i nuovi inserimenti.'
OBSERVATION_CATEGORY_PHYTOSANITARY = 'fitosanitario'
OBSERVATION_CATEGORY_ACCESS = 'viabilità'
OBSERVATION_CATEGORY_WASTE = 'rifiuti'

HARVEST = 'operazione di prelievo'
HARVESTS = 'operazioni di prelievo'

HARVEST_SPECIES = 'specie prelievo'
HARVEST_SPECIES_PLURAL = 'specie prelievo'

HARVEST_TRACTOR = 'trattore prelievo'
HARVEST_TRACTORS = 'trattori prelievo'

ERR_CSV_DUPLICATE_COLUMNS = 'Colonne CSV ripetute: {}.'
CSV_RULE_EXTRA_CELLS = 'più valori delle colonne dichiarate; controlla separatori e virgolette'
CSV_RULE_CHOICES = 'usa uno dei valori consentiti: {}'
CSV_RULE_PROXY_COEFFICIENTS = 'scegli una specie di riferimento oppure inserisci i coefficienti, senza combinarli'
ERR_CSV_FIELD_VALUE = '{} (valore «{}»): {}'

CARTOGRAPHY_GEOMETRY_INVALID = 'Le coordinate del disegno non sono valide.'
CARTOGRAPHY_ROAD_NEEDS_LINE = 'La strada deve essere composta da una sola linea. Unisci o elimina le parti separate.'
CARTOGRAPHY_LOCKED_BY = 'Questa compresa è in modifica da {owner}. Riprova dopo il salvataggio o l’annullamento.'
CARTOGRAPHY_LEASE_EXPIRED = 'La sessione di modifica è scaduta. Le modifiche locali sono conservate: verifica la connessione e riprova.'
CARTOGRAPHY_FILE_INVALID = 'Il file non contiene geometrie valide per il formato selezionato.'
CARTOGRAPHY_DXF_CRS_REQUIRED = 'Indica un codice EPSG valido per il file DXF.'
CARTOGRAPHY_DXF_UNSUPPORTED = 'Il DXF contiene geometrie non supportate. Esporta punti, linee e polilinee senza curve.'
CARTOGRAPHY_DXF_IGNORED_TEXT = 'Testi ignorati: {}.'
CARTOGRAPHY_DXF_IGNORED_CIRCLES = 'Cerchi ignorati: {}.'
CARTOGRAPHY_DXF_IGNORED_DIMENSIONS = 'Quote di misura ignorate: {}.'
CARTOGRAPHY_DXF_IGNORED_BLOCKS = 'Blocchi ignorati: {}.'
CARTOGRAPHY_SHAPE_CRS_REQUIRED = 'Seleziona il file .prj corrispondente oppure indica il codice EPSG dello Shapefile.'
CARTOGRAPHY_SHAPE_CRS_INVALID = 'Il file .prj non contiene un sistema di coordinate valido.'
CARTOGRAPHY_SHAPE_UNSUPPORTED = 'Lo Shapefile contiene geometrie non supportate. Sono ammessi punti, linee e poligoni.'
CARTOGRAPHY_SHAPE_NULL_RECORDS = 'Geometrie vuote ignorate: {}.'
CARTOGRAPHY_SHAPE_EXTRA_DIMENSIONS = 'Sono state importate solo le coordinate orizzontali; quote e misure aggiuntive sono state ignorate.'
CARTOGRAPHY_SHAPE_RING_REVIEW = 'Poligoni da verificare per l’orientamento degli anelli: {}.'
CARTOGRAPHY_SURVEY_NO_POINTS = 'Il rilevamento non contiene posizioni utilizzabili in questa compresa.'
CARTOGRAPHY_WRONG_REGION = 'Il rilievo non appartiene alla compresa selezionata.'
IPSO_ERR_POINT_REGION_REQUIRED = 'Per inviare un rilievo di punti occorre una compresa valida.'
CARTOGRAPHY_STALE = 'La cartografia è cambiata. Ricarica i dati e riprova.'
CARTOGRAPHY_REGION_EXISTS = 'Esiste già una compresa con questo nome.'
CARTOGRAPHY_REGION_IN_USE = 'Questa compresa è utilizzata in piani, rilievi o altri dati forestali.'
CARTOGRAPHY_REGION_REVIEW = 'Il contenuto della compresa è cambiato. Controlla di nuovo gli elementi da eliminare.'
CARTOGRAPHY_ROAD_TYPE_REQUIRED = 'Seleziona un tipo di viabilità attivo.'
MAP_PUBLISHED = 'Pubblicato'

CARTOGRAPHY_PARCEL_EXISTS = 'Esiste già una particella con questo nome nella compresa.'

CARTOGRAPHY_PARCEL_IN_USE = 'Questa particella è utilizzata in piani, rilievi o altri dati forestali.'
CARTOGRAPHY_PARCEL_OUTLINE_REQUIRED = 'Questa particella è in uso e deve conservare almeno un poligono.'
CARTOGRAPHY_CONFIRM_RENAME = 'Conferma il cambio di nome della particella.'
CARTOGRAPHY_BOUNDARY_OVERLAPS = 'Il nuovo confine si sovrappone a un altro poligono'
CARTOGRAPHY_VERTEX_REQUIRED = 'Questo vertice serve a mantenere un contorno valido o un confine condiviso.'
