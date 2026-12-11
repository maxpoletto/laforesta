// Italian user-facing strings for Ipso's classic-script shell.
// A future locale gets its own strings_<lang>.js catalog and loading references.
'use strict';

const S = {
  APP_TITLE: 'Ipso',
  APP_FREE_SURVEY_TITLE: 'Rilevamento libero alberi',
  SPECIES_OTHER: 'Altro',
  APP_UPDATE: 'Aggiorna app',
  APP_UPDATING: 'Aggiornamento…',

  // Mode select screen
  MODE_MARTELLATE: 'Martellata',
  MODE_SAMPLES: 'Rilevamento alberi',
  MODE_POINTS: 'Rilevamento punti',
  UPLOAD_PROGRESS: (n, total) => `Dati inviati: ${n}/${total}`,
  POINT_NAME: 'Nome del rilevamento',
  POINT_NOTE: 'Nota (facoltativa)',
  POINT_ADD: 'Registra punto',
  POINT_SAVE: 'Salva',
  POINT_LATITUDE: 'Latitudine',
  POINT_LONGITUDE: 'Longitudine',
  POINT_GPS_ERROR: 'Errore GPS',
  POINT_ERROR_VALUE: value => `±${value} m`,
  POINT_METRES: value => `${value} m`,
  POINT_KILOMETRES: value => `${value} km`,
  TRACE_POINT_COUNT: 'N. punti',
  TRACE_LENGTH: 'Lunghezza',
  TRACE_MEDIAN_ERROR: 'Errore GPS mediano',
  TRACE_START: 'Avvia traccia',
  TRACE_PAUSE: 'Pausa traccia',
  TRACE_PAUSED: 'Traccia in pausa',
  TRACE_SAVED: n => n === 1 ? '1 posizione salvata' : `${n} posizioni salvate`,
  POINT: 'Punto',
  TRACE: 'Traccia',
  POINT_FIX_COUNT: n => n === 1 ? '1 posizione' : `${n} posizioni`,
  END_POINTS: n => `La sessione contiene ${S.POINT_FIX_COUNT(n)}. ${S.END_ACTION_HINT}`,
  EMPTY_POINTS: 'Nessuna posizione registrata.',
  POINT_DONE: 'Rilevamento punti esportato.',
  POINT_UPLOADED: 'Rilevamento punti caricato.',
  GPS_WARNING: meters => `Attenzione: errore GPS superiore a ±${meters} m`,
  POINT_HEADERS: [
    'Rilevamento', 'Sequenza', 'Traccia', 'Ora GPS', 'Lat', 'Lon', 'Acc. (m)', 'Nota',
    'Operatore', 'Data', 'Compresa',
  ],
  MODE_FREE_SURVEYS: 'Rilevamenti liberi',
  MODE_OBSERVATIONS: 'Osservazione',
  MODE_PAI: 'PAI',
  MODE_MAP: 'Mappa',
  MODE_HISTORY: 'Storico',
  MODE_BACK: 'Indietro',

  // History screen
  HISTORY_EMPTY: 'Nessuna martellata o rilevamento disponibile.',
  HISTORY_SEARCH: 'Cerca…',
  HISTORY_NO_MATCH: 'Nessun risultato.',
  HISTORY_LOADING: 'Caricamento alberi…',
  HISTORY_NETWORK_REQUIRED:
    'Connessione necessaria per caricare questi alberi.',
  HISTORY_INVALID: 'Dati storici non validi.',
  HISTORY_MAP_COUNTS: (mapped, total) =>
    `Alberi con coordinate: ${mapped}/${total}`,
  HISTORY_TREE_DIAMETER: (value) => `D=${value} cm`,
  HISTORY_TREE_HEIGHT: (value) => `h=${value} m`,
  HISTORY_TREE_HEIGHT_MISSING: 'h=—',
  HISTORY_VOLUME_MISSING: n => `Volume non disponibile per ${n === 1 ? '1 albero' : n + ' alberi'}. Il totale include solo i volumi disponibili in Abies.`,
  HISTORY_COL_VOLUME: 'V (m³)',
  DATA_MISSING: '—',

  // Pre-session screen
  PRE_NEW_SESSION: 'Nuova martellata',
  PRE_NEW_SURVEY: 'Nuovo rilevamento',
  PRE_CONTINUE_SURVEYS: 'Rilevamenti da continuare',
  PRE_CONTINUE_OBSERVATIONS: 'Osservazioni da continuare',
  PRE_CONTINUE_MARKS: 'Martellate da continuare',
  PRE_NEW_SAMPLES: 'Nuovo rilevamento predefinito',
  PRE_NEW_FREE_SURVEY: 'Nuovo rilevamento libero',
  PRE_NEW_OBSERVATION: 'Nuova osservazione',
  PRE_OPERATOR: 'Operatore',
  PRE_DATA: 'Data',
  PRE_COMPRESA: 'Compresa',
  PRE_HARVEST_ITEM: 'Intervento',
  PRE_PICK_HARVEST_ITEM: '— scegli un intervento —',
  PRE_ACTIVE_HARVEST_PLAN: name => `Piano attivo: ${name}`,
  PRE_NO_ACTIVE_HARVEST_PLAN: 'Nessun piano attivo. Attiva un piano in Abies per iniziare una martellata.',
  PRE_NO_HARVEST_ITEMS: 'Il piano attivo non contiene interventi disponibili per la martellata.',
  PRE_HARVEST_REFERENCE_REQUIRED: 'Aggiorna i dati da Abies per scegliere un intervento. Le sessioni salvate restano disponibili.',
  PRE_PARTICELLA: 'Particella',
  PRE_SURVEY: 'Rilevamento',
  PRE_PICK_SURVEY: 'Rilevamento libero',
  PRE_CATASTROFATA: 'Piante catastrofate',
  PRE_PICK_COMPRESA: '— scegli una compresa —',
  PRE_START: 'Inizia',
  CATASTROFATE: 'catastrofate',
  TYPE_HIGHFOREST: 'Fustaia',
  TYPE_COPPICE: 'Ceduo',

  // Recording screen
  REC_GPS_WAITING: 'GPS in attesa…',
  REC_OUT_OF_BOUNDS: 'Fuori dai confini',
  REC_PARTICELLA_AUTO: '(automatica)',
  REC_PARTICELLA_PLACEHOLDER: '—',
  REC_SAMPLE_AREA: 'Particella/ADC',
  REC_SAMPLE_AREA_AUTO: '(automatica)',
  REC_SAMPLE_AREA_PLACEHOLDER: '—',
  REC_SAMPLE_AREA_OUT_OF_BOUNDS: 'Fuori dalle aree di saggio',
  REC_SPECIE: 'Specie',
  REC_PICK_SPECIE: '— scegli —',
  REC_NUMBER: 'Numero',
  REC_GRUPPO: 'Gruppo',
  REC_D: 'Diam (cm)',
  REC_H: 'Alt (m)',
  REC_AUTO_H_MISSING:
    'Non ci sono equazioni di altezza per questa combinazione di specie e compresa: inserisci l’altezza a mano.',
  REC_H_MEASURED: 'Altezza (h) misurata',
  REC_PRESERVED: 'Albero da preservare',
  REC_SAVE: 'Salva e prossimo',
  REC_MAP: 'Mappa',
  REC_VIEW_DATA: 'Dati',
  REC_END: 'Fine',
  CANCEL: 'Annulla',
  REC_TREE_NUMBER: 'albero n.',
  REC_OBSERVATION_TEXT: 'Descrizione',
  REC_OBSERVATION_CATEGORIES: 'Categorie',
  REC_OBSERVATION_PHOTOS: 'Foto',
  REC_OBSERVATION_PHOTOS_GALLERY: 'Foto da galleria',
  REC_OBSERVATION_PHOTOS_CAMERA: 'Scatta foto',
  REC_OBSERVATION_ADD_PHOTOS: 'Aggiungi foto',
  REC_OBSERVATION_PHOTO_OK: 'ok',
  REC_OBSERVATION_PHOTO_ERROR: 'errore',
  REC_OBSERVATION_PHOTOS_PROCESSING: (n) =>
    `Elaborazione ${n} foto…`,
  REC_OBSERVATION_NO_CATEGORIES: 'Nessuna categoria disponibile.',

  // Visualizza dati raccolti screen
  REC_LIST: 'Elenco',
  DATA_LIST_TAB: 'Elenco',
  DATA_SUMMARY_TAB: 'Riassunto',
  DATA_SUMMARY_LOADING: 'Calcolo del riassunto…',
  DATA_SUMMARY_ERROR: 'Impossibile calcolare il riassunto dendrometrico.',
  DATA_VOLUME_MISSING: n => `Volume non calcolabile per ${n === 1 ? '1 albero' : n + ' alberi'}: altezza o equazione non disponibile. Il totale include solo i volumi calcolabili.`,
  DATA_GROUPS: 'Gruppi',
  GROUP_TREE_COUNT: 'N. alberi',
  GROUP_VOLUME: 'Volume (m³)',
  GROUP_UNASSIGNED: 'Senza gruppo',
  GROUP_TOTAL: 'Totale',
  HISTORY_GROUPS_UNAVAILABLE: 'Gruppi non disponibili nella copia salvata. Connettiti per aggiornare i dati.',
  DATA_TREES: 'Alberi',
  DATA_OBSERVATIONS: 'Osservazioni',
  DATA_COUNT: 'Conteggio',
  DATA_COL_NUMBER: 'N.',
  DATA_COL_SPECIE: 'Specie',
  DATA_COL_PARTICELLA: 'Part.',
  DATA_COL_GRUPPO: 'Gruppo',
  DATA_COL_D: 'D',
  DATA_COL_H: 'h',
  DATA_COL_TEXT: 'Testo',
  DATA_COL_CATEGORIES: 'Categorie',
  DATA_COL_PHOTOS: 'Foto',
  DATA_COL_COORDS: 'Coordinate',
  DATA_CLOSE: 'Chiudi',
  DATA_EMPTY: 'Nessun albero registrato.',
  DATA_EMPTY_OBSERVATIONS: 'Nessuna osservazione registrata.',
  DATA_DELETE_TREE: 'Elimina albero',
  EDIT_MARK_TITLE: 'Modifica albero martellato',
  EDIT_MARK: 'Modifica albero',
  EDIT_SAVE: 'Salva',
  EDIT_HEIGHT_UNAVAILABLE: 'Equazione non disponibile. Inserisci l’altezza misurata.',
  EDIT_INVALID: 'Controlla specie, particella, numero, diametro e altezza.',
  EDIT_ERROR: detail => `Impossibile salvare le modifiche: ${detail}`,
  STORE_ERROR_EDIT_CONFLICT: 'Albero modificato in un’altra scheda. Chiudi e riapri la modifica.',
  STORE_ERROR_MARK_EDIT_ONLY: 'Si possono modificare solo alberi di una martellata in corso.',
  STORE_ERROR_GROUP_INVALID: 'Gruppo deve essere vuoto o una lettera da A a Z.',
  DATA_DELETE_OBSERVATION: 'Elimina osservazione',
  MAP_POSITION: 'Posizione attuale',
  MAP_FRAME: 'Inquadra la mappa',
  MAP_TOGGLE_COLORS: 'Cambia colori degli alberi',
  MAP_COLOR_TO_GROUP: 'Colora per gruppo',
  MAP_COLOR_TO_SPECIES: 'Colora per specie',
  MAP_COLORS_SPECIES: 'Colori per specie',
  MAP_COLORS_GROUP: 'Colori per gruppo',
  MAP_RECORD_GROUP: group => `Gruppo ${group}`,
  MAP_LAYERS: 'Visualizza',
  MAP_LAYER_PARCELS: 'Confini particelle',
  MAP_LAYER_ROADS: 'Viabilità',
  MAP_LAYER_DRAWINGS: 'Disegni',
  MAP_LAYERS_CONFIRM: 'Conferma',
  MAP_SHOW_DRAWING: name => `Mostra ${name}`,
  MAP_HIDE_DRAWING: name => `Nascondi ${name}`,
  MAP_DRAWING_REGION: (name, region) => `${name} · ${region}`,
  MAP_SHOW_ALL_DRAWINGS: 'Mostra tutti i disegni',
  MAP_HIDE_ALL_DRAWINGS: 'Nascondi tutti i disegni',
  MAP_NO_ROADS: 'Nessuna strada disponibile.',
  MAP_NO_DRAWINGS: 'Nessun disegno disponibile.',
  MAP_OVERLAYS_UNAVAILABLE: 'Viabilità e disegni non ancora disponibili sul dispositivo.',
  MAP_OVERLAYS_STALE: 'Viabilità e disegni potrebbero non essere aggiornati.',
  MAP_WAITING: 'GPS in attesa...',
  MAP_UNAVAILABLE: 'Mappa non disponibile',
  MAP_NO_GEOMETRY: 'Nessun elemento da inquadrare.',
  MAP_PAI_TOGGLE: 'Mostra/nascondi PAI esistenti',
  MAP_ERROR_LEAFLET_MISSING: 'Leaflet non disponibile',
  DATA_NO_GROUPS: 'Nessun gruppo assegnato.',

  // Resume modal
  RESUME_TITLE: 'Sessioni non chiuse',
  RESUME_BODY:
    'Hai una o più sessioni iniziate ma non esportate. Cosa vuoi farne?',
  RESUME_RESUME: 'Riprendi',
  RESUME_EXPORT: 'Esporta',
  RESUME_DISCARD: 'Scarta',
  RESUME_DISCARD_TITLE: 'Scarta sessione',
  RESUME_ARCHIVE_TITLE: 'Archivio locale',
  RESUME_ARCHIVE_BODY:
    'Sessioni chiuse conservate sul dispositivo. Puoi esportare di nuovo una copia CSV.',
  RESUME_STATUS_EXPORTED: 'esportata',
  RESUME_STATUS_ABANDONED: 'scartata',
  RESUME_CLOSE: 'Continua',
  RESUME_DISCARD_CONFIRM:
    'Scartare questa sessione? Resterà nell’archivio locale per una nuova esportazione.',

  // Confirm-end modal
  END_TITLE: 'Termina sessione',
  END_ACTION_HINT:
    'Metti in pausa per continuare più tardi, oppure esporta per caricare i dati sul server.',
  END_BODY: (n) =>
    `La sessione contiene ${n} alber${n === 1 ? 'o' : 'i'}. ` +
    S.END_ACTION_HINT,
  END_BODY_OBSERVATIONS: (n) =>
    `La sessione contiene ${n} osservazion${n === 1 ? 'e' : 'i'}. ` +
    S.END_ACTION_HINT,
  END_PAUSE: 'Pausa',
  END_PAUSE_HINT: 'salva solo su questo dispositivo.',
  END_CONFIRM: 'Esporta',

  // Done screen
  DONE_TITLE: 'Sessione esportata',
  DONE_BODY: (n) =>
    `${n} alber${n === 1 ? 'o' : 'i'} salvat${n === 1 ? 'o' : 'i'} su CSV.`,
  DONE_BODY_OBSERVATIONS: (n) =>
    `${n} osservazion${n === 1 ? 'e' : 'i'} salvat${n === 1 ? 'a' : 'e'} su CSV.`,
  DONE_EMPTY_TITLE: 'Sessione chiusa',
  DONE_EMPTY_BODY: 'Nessun albero registrato.',
  DONE_EMPTY_BODY_OBSERVATIONS: 'Nessuna osservazione registrata.',
  DONE_NEW: 'Nuova sessione',

  // Persistent-storage banner
  STORAGE_OK: '',
  STORAGE_WARNING:
    'Memoria non protetta — completa ed esporta la sessione oggi.',
  REFERENCE_OFFLINE_WARNING:
    'Modalità offline — uso i dati di riferimento e la mappa salvati. ' +
    'Le modifiche recenti in Abies potrebbero non essere disponibili.',

  // Toasts and errors
  GPS_DENIED:
    'GPS non consentito: abilita la posizione per registrare gli alberi.',
  GPS_PERMISSION_BANNER:
    'Permesso GPS non concesso. Ipso richiede le coordinate: abilita la ' +
    'posizione per questo sito nelle impostazioni del browser.',
  BACKUP_SAVED: (n) => `Backup CSV salvato (${n} alberi).`,
  BACKUP_SAVED_OBSERVATIONS: (n) => `Backup CSV salvato (${n} osservazioni).`,
  CSV_HEADER_SAMPLE_AREA: 'Area saggio',
  CSV_HEADER_PRESERVED: 'PAI',
  CSV_HEADER: [
    'Data', 'Compresa', 'Particella', 'Catastrofata',
    'Numero', 'Genere', 'D_cm', 'H_m', 'H_measured',
    'Lat', 'Lon', 'Acc_m', 'Operatore',
  ],
  CSV_HEADER_OBSERVATIONS: [
    'Data', 'Compresa', 'Testo', 'Categorie', 'Lat', 'Lon', 'Acc_m',
    'Operatore', 'Foto', 'Nomi foto',
  ],
  CSV_FILENAME_OBSERVATIONS: 'osservazioni',
  CSV_FILENAME_CATASTROFATE: 'catastrofate',
  CSV_ERROR_DATE_FORMAT: (value) => `Data CSV non valida: ${value}`,
  STORE_ERROR_DB_BLOCKED:
    'Database Ipso bloccato da una scheda precedente.',
  STORE_ERROR_TX_ABORTED: 'Transazione Ipso annullata.',
  STORE_ERROR_SESSION_NOT_FOUND: (id) => `Sessione Ipso non trovata: ${id}`,
  STORE_ERROR_SESSION_NOT_OPEN: 'La sessione non è più aperta per la registrazione.',
  STORE_ERROR_SESSION_CHANGED: 'La sessione è cambiata. Ripeti la chiusura per esportare tutti i dati.',
  STORE_ERROR_TREE_NOT_FOUND: (id) => `Albero Ipso non trovato: ${id}`,
  STORE_ERROR_TREE_SESSION_MISMATCH:
    'Albero Ipso non appartenente alla sessione.',
  ERROR_GEO_UNAVAILABLE: 'geo.js non disponibile',
  ERROR_HTTP_STATUS: (status) => `HTTP ${status}`,
  ERROR_TOKEN_MISSING: 'Token Ipso mancante',
  ERROR_REFERENCE_INVALID: 'reference.json non valido',
  UPLOAD_ERROR_PHOTO_COUNT: (max) => `Massimo ${max} foto per osservazione.`,
  UPLOAD_ERROR_PHOTO_SESSION_COUNT: (max) => `Massimo ${max} foto per invio. La sessione rimane modificabile.`,
  UPLOAD_ERROR_PHOTO_BYTES: 'Una foto supera il limite di dimensione. Ridimensionarla o rimuoverla prima di inviare.',
  UPLOAD_ERROR_PHOTO_PIXELS: 'Una foto supera il limite di risoluzione. Ridimensionarla o rimuoverla prima di inviare.',
  ERROR_GEOJSON_INVALID: 'GeoJSON non valido',
  TOAST_REFERENCE_LOAD_ERROR: (detail) =>
    `Errore caricamento reference.json: ${detail}`,
  TOAST_TERRENI_LOAD_ERROR: (detail) =>
    `Errore caricamento mappa: ${detail}`,
  TOAST_DB_OPEN_ERROR: (detail) => `Errore apertura database: ${detail}`,
  TOAST_BOOT_CACHE_ERROR: (detail) =>
    `Errore dati offline: ${detail}`,
  TOAST_REFERENCE_REQUIRED:
    'Dati di riferimento non disponibili. Puoi esportare la sessione, ma non riprenderla.',
  TOAST_SESSION_START_ERROR: (detail) =>
    `Errore avvio sessione: ${detail}`,
  TOAST_SAVE_ERROR: (detail) => `Errore salvataggio: ${detail}`,
  TOAST_SAVE_FOLLOWUP_ERROR: (detail) => `Dato salvato. Errore nelle operazioni successive: ${detail}`,
  TOAST_DUPLICATE_NUMBER: (number) =>
    `Numero ${number} già registrato in questa particella/area.`,
  TOAST_DELETE_ERROR: (detail) => `Errore eliminazione: ${detail}`,
  TOAST_EXPORT_ERROR: (detail) => `Errore esportazione: ${detail}`,
  TOAST_PHOTO_PROCESS_ERROR: (detail) =>
    `Errore elaborazione foto: ${detail}`,
  TOAST_UPLOAD_SIZE_WARNING: (size, max) =>
    `Foto selezionate: ${size}. Il limite di caricamento è ${max}.`,
  TOAST_UPLOAD_STATE_ERROR: (detail) =>
    `Errore salvataggio stato upload: ${detail}`,
  TOAST_STATE_SAVE_ERROR: (detail) => `Errore salvataggio stato: ${detail}`,
  TOAST_MAP_POINTS_LOAD_ERROR: (detail) =>
    `Errore caricamento punti mappa: ${detail}`,
  TOAST_HISTORY_LOAD_ERROR: (detail) =>
    `Errore caricamento storico: ${detail}`,
  TOAST_DATA_LOAD_ERROR: (detail) => `Errore caricamento dati: ${detail}`,
  TOAST_BOOT_ERROR: (detail) => `Errore avvio: ${detail}`,

  // Upload screen
  UPLOAD_TITLE: 'Caricamento in corso',
  UPLOAD_ATTEMPT: (n) => `Tentativo ${n}`,
  UPLOAD_BAIL: 'Annulla caricamento e salva solo sul telefono',
  UPLOAD_SUCCESS_TOAST: 'Caricamento completato',
  UPLOAD_LOCAL_ONLY_TOAST: 'Salvato solo sul telefono',
  UPLOAD_ERROR_AUTH:
    'Errore di autenticazione. Contatta lo sviluppatore.',
  UPLOAD_ERROR_CONFLICT:
    'La sessione risulta già caricata con contenuto diverso. ' +
    'Contatta l\'ufficio.',
  UPLOAD_ERROR_INVALID:
    'Il server ha rifiutato il file. Contatta lo sviluppatore.',
  UPLOAD_ERROR_TOO_LARGE:
    'File troppo grande per il server. Riduci il numero di foto o salva solo sul telefono.',
  UPLOAD_ERROR_NETWORK: 'Errore di rete. Riprovo…',
  UPLOAD_ERROR_SERVER: 'Errore del server. Riprovo…',
  UPLOAD_ERROR_RATE_LIMITED: 'Server occupato. Riprovo…',
  UPLOAD_NEXT_RETRY_IN: (s) => `Prossimo tentativo fra ${s} s`,
  UPLOAD_ERROR_CONTEXT_MISSING: 'Contesto caricamento mancante.',
  UPLOAD_ERROR_POINT_REGION_REQUIRED: 'Per inviare un rilievo di punti occorre una compresa valida.',
  UPLOAD_ERROR_MODE_UNSUPPORTED: 'Modalità non supportata per il caricamento.',
  UPLOAD_ERROR_SPECIES_ID_MISSING: (name) =>
    `Specie senza ID Abies: ${name || ''}`,
  UPLOAD_ERROR_REGION_ID_MISSING: (compresa) =>
    `Compresa senza ID Abies: ${compresa || ''}`,
  UPLOAD_ERROR_PARCEL_ID_MISSING: (compresa, particella) =>
    `Particella senza ID Abies: ${compresa || ''}/${particella || ''}`,
  UPLOAD_ERROR_NUMBER_REQUIRED: (i) =>
    `Riga ${i}: numero obbligatorio.`,
  UPLOAD_ERROR_NUMBER_DUPLICATE: (i) =>
    `Riga ${i}: numero già usato nella stessa particella/area.`,
  UPLOAD_ERROR_NUMBER_ALREADY_USED: (i) =>
    `Riga ${i}: numero già presente in Abies.`,

  // Resume modal — upload variant
  UPLOAD_RESUME_TITLE: 'Sessioni in attesa di caricamento',
  UPLOAD_RESUME_DO_NOW: 'Carica ora',
  UPLOAD_RESUME_KEEP_LOCAL: 'Mantieni solo locale',
  UPLOAD_DONE_BODY: (n) =>
    `${n} alber${n === 1 ? 'o' : 'i'} caricat${n === 1 ? 'o' : 'i'} sul server.`,
  UPLOAD_DONE_BODY_OBSERVATIONS: (n) =>
    `${n} osservazion${n === 1 ? 'e' : 'i'} caricat${n === 1 ? 'a' : 'e'} sul server.`,

  // "Where" formatter used in the recording-screen header (initial
  // paint, before GPS commits the first parcel), the app-bar
  // sub-status, and the resume modal. Particella is per-tree post-v4,
  // so we no longer have a single representative value at the session
  // level — the header shows just the compresa (suffixed for
  // catastrofate sessions). The recording-screen header is then
  // overwritten dynamically by the parcel-locator subscriber.
  where(session) {
    if (!session) return '';
    if (session.point_set_name) return session.point_set_name;
    if (session.catastrofata) {
      return `${session.compresa} · ${S.CATASTROFATE}`;
    }
    return session.compresa;
  },
};

if (typeof module !== 'undefined') module.exports = { S };
