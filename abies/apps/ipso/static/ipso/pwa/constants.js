// Ipso PWA wire identifiers.
//
// Keep these aligned with config/constants.py and base/js/constants.js. The
// offline PWA uses classic scripts, so it cannot synchronously import the
// shared ES module constants at parse time.
'use strict';

const UPLOAD_SCHEMA_VERSION = 1;
const DEFAULT_SAMPLE_RADIUS_M = 12;

const IPSO_MODE_MARTELLATE = 'martellate';
const IPSO_MODE_SAMPLES = 'samples';
const IPSO_MODE_FREE_SURVEY = 'free_survey';
const IPSO_MODE_OBSERVATIONS = 'observations';
const IPSO_MODE_POINTS = 'points';
const IPSO_MODE_MAP = 'map';
const IPSO_UPLOAD_MULTIPART_PAYLOAD_FIELD = 'payload';
const IPSO_UPLOAD_MULTIPART_PHOTO_PREFIX = 'photo:';
const IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX = 'sampling_survey:';
const IPSO_WORK_PACKAGE_HARVEST_PREFIX = 'harvest:';
const IPSO_REF_HARVEST_PLAN = 'harvest_plan';
const IPSO_REF_OPERATOR_MAX_NUMBERS = 'operator_max_numbers';

const IPSO_REF_SAMPLING = 'sampling';
const IPSO_REF_SURVEYS = 'surveys';
const IPSO_REF_SAMPLE_AREAS = 'sample_areas';
const IPSO_REF_SAMPLE_AREA_MAX_NUMBERS = 'sample_area_max_numbers';
const IPSO_REF_PAI = 'pai';
const IPSO_REF_PRESERVED_TREES = 'preserved_trees';
const IPSO_REF_SPECIES = 'species';
const IPSO_REF_PARCELS = 'parcels';
const FIELD_REGIONS = 'regions';
const IPSO_REF_HYPSOMETRY = 'ipsometrica';
const IPSO_REF_HYPSOMETRY_IDS = 'hypsometry_by_id';
const IPSO_REF_OBSERVATION_CATEGORIES = 'observation_categories';
const IPSO_REF_UPLOAD = 'upload';
const IPSO_REF_HISTORY = 'history';
const IPSO_HISTORY_MARK = 'mark';
const IPSO_HISTORY_SURVEY = 'survey';
const HISTORY_CACHE_TTL_MS = 60 * 60 * 1000;

const FIELD_ID = 'id';
const FIELD_SESSION_ID = 'session_id';
const FIELD_MODE = 'mode';
const FIELD_SCHEMA_VERSION = 'schema_version';
const FIELD_REFERENCE_VERSION = 'reference_version';
const FIELD_WORK_PACKAGE_ID = 'work_package_id';
const FIELD_OPERATOR = 'operator';
const FIELD_CREATED_AT = 'created_at';
const FIELD_COMPLETED_AT = 'completed_at';
const FIELD_DAMAGED = 'damaged';
const FIELD_REGION_ID = 'region_id';
const FIELD_CLIENT_RECORD_ID = 'client_record_id';
const FIELD_CLIENT_PHOTO_ID = 'client_photo_id';
const FIELD_DATE = 'date';
const FIELD_PARCEL_ID = 'parcel_id';
const FIELD_SPECIES = 'species';
const FIELD_SPECIES_ID = 'species_id';
const FIELD_SELECTABLE = 'selectable';
const FIELD_NUMBER = 'number';
const FIELD_GROUP = 'group';
const FIELD_MAX_TREE_NUMBER = 'max_tree_number';
const FIELD_D_CM = 'd_cm';
const FIELD_H_M = 'h_m';
const FIELD_H_MEASURED = 'h_measured';
const FIELD_HYPSO_PARAM_SET_ID = 'hypso_param_set_id';
const FIELD_LAT = 'lat';
const FIELD_LON = 'lon';
const FIELD_ACC_M = 'acc_m';
const FIELD_SAMPLE_AREA_ID = 'sample_area_id';
const FIELD_SAMPLE_GRID_ID = 'sample_grid_id';
const FIELD_SURVEY_ID = 'survey_id';
const FIELD_R_M = 'r_m';
const FIELD_COPPICE = 'coppice';
const FIELD_SHOOT = 'shoot';
const FIELD_STANDARD = 'standard';
const FIELD_L10_MM = 'l10_mm';
const FIELD_PRESSLER_COEFF = 'pressler_coeff';
const FIELD_PRESERVED = 'preserved';
const FIELD_ESTIMATED_BIRTH_YEAR = 'estimated_birth_year';
const FIELD_NOTE = 'note';
const FIELD_CSV_TEXT = 'csv_text';
const FIELD_TEXT = 'text';
const FIELD_CATEGORY_IDS = 'category_ids';
const FIELD_CATEGORIES = 'categories';
const FIELD_PHOTOS = 'photos';
const FIELD_CONTENT_TYPE = 'content_type';
const FIELD_SIZE_BYTES = 'size_bytes';
const FIELD_MAX_BYTES = 'max_bytes';
const FIELD_WIDTH_PX = 'width_px';
const FIELD_HEIGHT_PX = 'height_px';
const FIELD_ORIGINAL_SIZE_BYTES = 'original_size_bytes';
const FIELD_ORIGINAL_WIDTH_PX = 'original_width_px';
const FIELD_ORIGINAL_HEIGHT_PX = 'original_height_px';
const FIELD_CONVERSION_STATUS = 'conversion_status';
const FIELD_CONVERSION_REASON = 'conversion_reason';
const FIELD_ORIGINAL_FILENAME = 'original_filename';
const FIELD_KIND = 'kind';
const FIELD_LABEL = 'label';
const FIELD_YEAR = 'year';
const FIELD_DETAIL_URL = 'detail_url';
const FIELD_TREE_COUNT = 'tree_count';
const FIELD_MAPPED_TREE_COUNT = 'mapped_tree_count';
const FIELD_TREES = 'trees';
const FIELD_VOLUME_COEFFICIENTS = 'volume_coefficients';
const FIELD_VOLUME_M3 = 'volume_m3';
const FIELD_PARCEL = 'parcel';
const FIELD_DIAMETER_CLASS_MODE = 'diameter_class_mode';
const IPSO_REF_SPECIES_NAMES = 'species_names';

const PHOTO_CONVERSION_CONVERTED = 'converted';
const PHOTO_CONVERSION_ORIGINAL = 'original';
const PHOTO_CONVERSION_UNAVAILABLE = 'unavailable';
const PHOTO_CONVERSION_FAILED = 'failed';
const FIELD_TAKEN_AT = 'taken_at';

const SESSION = 'session';
const RECORDS = 'records';
const IPSO_SECRET_HASH_PARAM = 'secret';
const IPSO_BEARER_STORAGE_KEY = 'ipso.bearer_token';
const IPSO_INSTALL_COOKIE = 'ipso.install_secret';
const IPSO_INSTALL_COOKIE_MAX_AGE_S = 365 * 24 * 60 * 60;
const IPSO_OPERATOR_STORAGE_KEY = 'ipso.operatore';
const IPSO_SPECIES_STORAGE_KEY = 'ipso.specie';
const IPSO_BASEMAP_STORAGE_KEY = 'ipso.basemap';

const GPS_STALE_MS = 10000;
const GPS_GREEN_M = 5;
const SAVE_COOLDOWN_MS = 300;
const SAVE_COOLDOWN_RECHECK_MS = SAVE_COOLDOWN_MS + 20;

const PRESSLER_DEFAULT = '2.00';

function ipsoPositiveInt(value) {
  return Number.isInteger(value) && value > 0 ? value : null;
}

if (typeof module !== 'undefined') {
  module.exports = {
    FIELD_VOLUME_COEFFICIENTS, FIELD_DIAMETER_CLASS_MODE,
    FIELD_VOLUME_M3, FIELD_GROUP,
    FIELD_PARCEL,
    IPSO_REF_SPECIES_NAMES,
    IPSO_WORK_PACKAGE_HARVEST_PREFIX, IPSO_REF_HARVEST_PLAN, IPSO_REF_OPERATOR_MAX_NUMBERS,
    UPLOAD_SCHEMA_VERSION,
    DEFAULT_SAMPLE_RADIUS_M,
    IPSO_MODE_MARTELLATE,
    IPSO_MODE_SAMPLES,
    IPSO_MODE_FREE_SURVEY,
    IPSO_MODE_OBSERVATIONS,
    IPSO_MODE_POINTS, IPSO_MODE_MAP,
    IPSO_UPLOAD_MULTIPART_PAYLOAD_FIELD,
    IPSO_UPLOAD_MULTIPART_PHOTO_PREFIX,
    IPSO_WORK_PACKAGE_SAMPLING_SURVEY_PREFIX,
    IPSO_REF_SAMPLING,
    IPSO_REF_SURVEYS,
    IPSO_REF_SAMPLE_AREAS,
    IPSO_REF_SAMPLE_AREA_MAX_NUMBERS,
    IPSO_REF_PAI,
    IPSO_REF_PRESERVED_TREES,
    IPSO_REF_SPECIES,
    IPSO_REF_PARCELS, FIELD_REGIONS,
    IPSO_REF_HYPSOMETRY,
    IPSO_REF_HYPSOMETRY_IDS,
    IPSO_REF_OBSERVATION_CATEGORIES,
    IPSO_REF_UPLOAD,
    IPSO_REF_HISTORY,
    IPSO_HISTORY_MARK,
    IPSO_HISTORY_SURVEY,
    HISTORY_CACHE_TTL_MS,
    FIELD_ID,
    FIELD_SESSION_ID,
    FIELD_MODE,
    FIELD_SCHEMA_VERSION,
    FIELD_REFERENCE_VERSION,
    FIELD_WORK_PACKAGE_ID,
    FIELD_OPERATOR,
    FIELD_CREATED_AT,
    FIELD_COMPLETED_AT,
    FIELD_DAMAGED,
    FIELD_REGION_ID,
    FIELD_CLIENT_RECORD_ID,
    FIELD_CLIENT_PHOTO_ID,
    FIELD_DATE,
    FIELD_PARCEL_ID,
    FIELD_SPECIES,
    FIELD_SPECIES_ID,
    FIELD_SELECTABLE,
    FIELD_NUMBER,
    FIELD_MAX_TREE_NUMBER,
    FIELD_D_CM,
    FIELD_H_M,
    FIELD_H_MEASURED,
    FIELD_HYPSO_PARAM_SET_ID,
    FIELD_LAT,
    FIELD_LON,
    FIELD_ACC_M,
    FIELD_SAMPLE_AREA_ID,
    FIELD_SAMPLE_GRID_ID,
    FIELD_SURVEY_ID,
    FIELD_R_M,
    FIELD_COPPICE,
    FIELD_SHOOT,
    FIELD_STANDARD,
    FIELD_L10_MM,
    FIELD_PRESSLER_COEFF,
    FIELD_PRESERVED,
    FIELD_ESTIMATED_BIRTH_YEAR,
    FIELD_NOTE,
    FIELD_CSV_TEXT,
    FIELD_TEXT,
    FIELD_CATEGORY_IDS,
    FIELD_CATEGORIES,
    FIELD_PHOTOS,
    FIELD_CONTENT_TYPE,
    FIELD_SIZE_BYTES,
    FIELD_MAX_BYTES,
    FIELD_WIDTH_PX,
    FIELD_HEIGHT_PX,
    FIELD_ORIGINAL_SIZE_BYTES,
    FIELD_ORIGINAL_WIDTH_PX,
    FIELD_ORIGINAL_HEIGHT_PX,
    FIELD_CONVERSION_STATUS,
    FIELD_CONVERSION_REASON,
    FIELD_ORIGINAL_FILENAME,
    FIELD_KIND,
    FIELD_LABEL,
    FIELD_YEAR,
    FIELD_DETAIL_URL,
    FIELD_TREE_COUNT,
    FIELD_MAPPED_TREE_COUNT,
    FIELD_TREES,
    PHOTO_CONVERSION_CONVERTED,
    PHOTO_CONVERSION_ORIGINAL,
    PHOTO_CONVERSION_UNAVAILABLE,
    PHOTO_CONVERSION_FAILED,
    FIELD_TAKEN_AT,
    SESSION,
    RECORDS,
    IPSO_SECRET_HASH_PARAM,
    IPSO_BEARER_STORAGE_KEY,
    IPSO_INSTALL_COOKIE,
    IPSO_INSTALL_COOKIE_MAX_AGE_S,
    IPSO_OPERATOR_STORAGE_KEY,
    IPSO_SPECIES_STORAGE_KEY,
    IPSO_BASEMAP_STORAGE_KEY,
    GPS_STALE_MS, GPS_GREEN_M,
    SAVE_COOLDOWN_MS,
    SAVE_COOLDOWN_RECHECK_MS,
    PRESSLER_DEFAULT,
    ipsoPositiveInt,
  };
  Object.assign(globalThis, module.exports);
}
