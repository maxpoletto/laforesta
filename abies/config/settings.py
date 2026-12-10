"""Django settings for Abies."""

import os
import subprocess
from datetime import timedelta
from pathlib import Path

from config.constants import IPSO_UPLOAD_MAX_BYTES_DEFAULT

BASE_DIR = Path(__file__).resolve().parent.parent


def _git_describe_version():
    try:
        return subprocess.check_output(
            ['git', 'describe', '--tags', '--always', '--dirty'],
            cwd=BASE_DIR,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return ''


ABIES_VERSION = (
    os.environ.get('ABIES_VERSION', '').strip() or _git_describe_version()
).removeprefix('abies-')

# Data lives outside the Django project tree in production (Docker mount).
# In dev, it sits at BASE_DIR / 'data'.
DATA_DIR = BASE_DIR / 'data'
DIGEST_DIR = DATA_DIR / 'digests'
GEO_DIR = DATA_DIR / 'geo'
SATELLITE_DIR = Path(os.environ.get(
    'ABIES_SATELLITE_DIR', str(DATA_DIR / 'satellite'),
))
MAP_CONTEXT_DIR = Path(os.environ.get(
    'ABIES_MAP_CONTEXT_DIR', str(DATA_DIR / 'map-context'),
))
TERRAIN_DIR = Path(os.environ.get('ABIES_TERRAIN_DIR', str(DATA_DIR / 'terrain')))
IPSO_INBOX_DIR = Path(os.environ.get(
    'ABIES_IPSO_INBOX_DIR', str(DATA_DIR / 'ipso-inbox'),
))
OBSERVATION_MEDIA_DIR = DATA_DIR / 'observation-media'
RUNTIME_SNAPSHOT_LOCK_PATH = DATA_DIR / '.runtime-snapshot.lock'
OBSERVATION_THUMBNAIL_DIR = DATA_DIR / 'observation-thumbnails'
# Input bounds apply before decoding; stored images are <=1024 px, JPEG 85.
OBSERVATION_PHOTO_MAX_BYTES = int(os.environ.get('ABIES_PHOTO_MAX_BYTES', 12 * 1024 * 1024))
OBSERVATION_UPLOAD_MAX_BYTES = int(os.environ.get('ABIES_PHOTO_UPLOAD_MAX_BYTES', 30 * 1024 * 1024))
OBSERVATION_PHOTO_MAX_PIXELS = int(os.environ.get('ABIES_PHOTO_MAX_PIXELS', 50_000_000))
OBSERVATION_MAX_PHOTOS = int(os.environ.get('ABIES_OBSERVATION_MAX_PHOTOS', 20))
OBSERVATION_UPLOAD_MAX_PHOTOS = int(os.environ.get('ABIES_PHOTO_UPLOAD_MAX_COUNT', 100))
FILE_UPLOAD_HANDLERS = [
    'apps.base.uploads.ObservationUploadHandler',
    'django.core.files.uploadhandler.MemoryFileUploadHandler',
    'django.core.files.uploadhandler.TemporaryFileUploadHandler',
]
API_READ_RATE_LIMIT = int(os.environ.get(
    'ABIES_API_READ_RATE_LIMIT', '300',
))
API_WRITE_RATE_LIMIT = int(os.environ.get(
    'ABIES_API_WRITE_RATE_LIMIT', '60',
))
API_TILE_RATE_LIMIT = int(os.environ.get('ABIES_API_TILE_RATE_LIMIT', '3000'))
API_UPLOAD_RATE_LIMIT = int(os.environ.get('ABIES_API_UPLOAD_RATE_LIMIT', '600'))
API_LEASE_RATE_LIMIT = int(os.environ.get('ABIES_API_LEASE_RATE_LIMIT', '120'))
API_RATE_WINDOW_S = int(os.environ.get(
    'ABIES_API_RATE_WINDOW_S', '60',
))
IPSO_SECRET = os.environ.get('ABIES_IPSO_SECRET', '').strip()
IPSO_UPLOAD_MAX_BYTES = int(os.environ.get(
    'ABIES_IPSO_UPLOAD_MAX_BYTES', str(IPSO_UPLOAD_MAX_BYTES_DEFAULT),
))
IPSO_UPLOAD_MAX_RECORDS = int(os.environ.get(
    'ABIES_IPSO_UPLOAD_MAX_RECORDS', '500',
))
IPSO_UPLOAD_RATE_LIMIT = int(os.environ.get(
    'ABIES_IPSO_UPLOAD_RATE_LIMIT', '60',
))
IPSO_UPLOAD_RATE_WINDOW_S = int(os.environ.get(
    'ABIES_IPSO_UPLOAD_RATE_WINDOW_S', '60',
))
IPSO_UPLOAD_TRUSTED_PROXIES = tuple(
    p.strip() for p in os.environ.get(
        'ABIES_IPSO_UPLOAD_TRUSTED_PROXIES',
        '127.0.0.1,::1,172.16.0.0/12',
    ).split(',') if p.strip()
)

ABIES_INSTANCE = (
    os.environ.get('ABIES_INSTANCE', 'local').strip().lower() or 'local'
)

_DEFAULT_SECRET_KEY = 'django-insecure-change-me-before-deployment'
MS_OAUTH_BROAD_TENANTS = frozenset({'common', 'organizations', 'consumers'})


def _env_bool(name, *, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}


def _required_env(name):
    value = os.environ.get(name, '').strip()
    if not value:
        raise RuntimeError(f'{name} must be set')
    return value


DEBUG = _env_bool('DJANGO_DEBUG', default=False)
SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', '').strip()

if DEBUG and not SECRET_KEY:
    SECRET_KEY = _DEFAULT_SECRET_KEY
elif not SECRET_KEY:
    raise RuntimeError('DJANGO_SECRET_KEY must be set when DEBUG=0')
elif SECRET_KEY == _DEFAULT_SECRET_KEY:
    raise RuntimeError(
        'DJANGO_SECRET_KEY must not use the development default when DEBUG=0',
    )

# Comma-separated host list via env; '*' is only acceptable in dev.
_hosts = os.environ.get('DJANGO_ALLOWED_HOSTS', '').strip()
if _hosts:
    ALLOWED_HOSTS = [h.strip() for h in _hosts.split(',') if h.strip()]
elif DEBUG:
    ALLOWED_HOSTS = ['*']
else:
    raise RuntimeError('DJANGO_ALLOWED_HOSTS must be set when DEBUG=0')

# Comma-separated origins for CSRF (e.g. 'https://abies.example.org').
_csrf = os.environ.get('DJANGO_CSRF_TRUSTED_ORIGINS', '').strip()
CSRF_TRUSTED_ORIGINS = [o.strip() for o in _csrf.split(',') if o.strip()]

_ms_oauth_client_id = os.environ.get('MS_OAUTH_CLIENT_ID', '').strip()
_ms_oauth_secret = os.environ.get('MS_OAUTH_SECRET', '').strip()
_ms_oauth_tenant = os.environ.get('MS_OAUTH_TENANT', '').strip()

if bool(_ms_oauth_client_id) != bool(_ms_oauth_secret):
    raise RuntimeError(
        'MS_OAUTH_CLIENT_ID and MS_OAUTH_SECRET must be set together',
    )
if _ms_oauth_client_id and not _ms_oauth_tenant:
    raise RuntimeError(
        'MS_OAUTH_TENANT must be set when Microsoft OAuth env credentials are set',
    )
if _ms_oauth_tenant.lower() in MS_OAUTH_BROAD_TENANTS:
    raise RuntimeError('MS_OAUTH_TENANT must pin a single Entra tenant')
if not DEBUG and not IPSO_SECRET:
    raise RuntimeError('ABIES_IPSO_SECRET must be set when DEBUG=0')

ABIES_APP_NAME = _required_env('ABIES_APP_NAME')
ABIES_BRAND_NAME = _required_env('ABIES_BRAND_NAME')
ABIES_SITE_TITLE = _required_env('ABIES_SITE_TITLE')
ABIES_BRAND_LOGO_STATIC = 'base/img/brand-logo.png'
ABIES_BRAND_FAVICON_STATIC = 'base/img/brand-favicon.gif'

# Apache terminates TLS and forwards plain HTTP; trust the X-Forwarded-Proto
# header so Django recognises the request as secure for cookie flags, etc.
SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
USE_X_FORWARDED_HOST = True

# Django's default Referrer-Policy is 'same-origin', which strips Referer
# entirely on cross-origin requests.  OpenStreetMap's tile usage policy
# requires a Referer header on tile requests (see osm.wiki/Blocked) — under
# 'same-origin' the browser sends nothing and OSM returns 403.  The modern
# default 'strict-origin-when-cross-origin' sends only the origin
# (e.g. 'https://abies.example.org/') on cross-origin requests, which is
# enough to satisfy OSM without leaking the full URL or query string.
SECURE_REFERRER_POLICY = 'strict-origin-when-cross-origin'

# Production is HTTPS-only behind Apache. Keep these aligned with
# `manage.py check --deploy --fail-level WARNING` in bin/deploy.
if not DEBUG:
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_SSL_REDIRECT = True
    SECURE_HSTS_SECONDS = int(os.environ.get(
        'DJANGO_SECURE_HSTS_SECONDS', '31536000',
    ))
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_HSTS_PRELOAD = True

# --- Apps -------------------------------------------------------------------

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'django.contrib.sites',
    # Third-party
    'allauth',
    'allauth.account',
    'allauth.socialaccount',
    'allauth.socialaccount.providers.microsoft',
    'axes',
    'simple_history',
    # Project
    'apps.base',
    'apps.ipso',
    'apps.prelievi',
    'apps.bosco',
    'apps.campionamenti',
    'apps.controllo',
    'apps.impostazioni',
    'apps.piano_di_taglio',
    'apps.mannesi',
]

SITE_ID = 1

# --- Auth --------------------------------------------------------------------

AUTH_USER_MODEL = 'base.User'

AUTHENTICATION_BACKENDS = [
    'axes.backends.AxesStandaloneBackend',
    'allauth.account.auth_backends.AuthenticationBackend',
]

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

SESSION_COOKIE_AGE = 43200  # 12 hours

LOGIN_URL = '/login/'
LOGIN_REDIRECT_URL = '/prelievi'

# JSON CSV imports and Ipso multipart uploads carry operator-provided file
# bytes in request bodies. Django's 2.5 MiB default is too tight, so keep an
# explicit ceiling aligned with the Ipso upload default and allow deployment
# overrides.
DATA_UPLOAD_MAX_MEMORY_SIZE = int(os.environ.get(
    'DJANGO_DATA_UPLOAD_MAX_MEMORY_SIZE', str(IPSO_UPLOAD_MAX_BYTES_DEFAULT),
))

# --- allauth -----------------------------------------------------------------

ACCOUNT_LOGIN_METHODS = {'username'}
ACCOUNT_SIGNUP_FIELDS = ['username*', 'password1*', 'password2*']
ACCOUNT_EMAIL_VERIFICATION = 'none'
ACCOUNT_LOGIN_ON_GET = True
# Disable allauth's own signup — users are created by admins.
ACCOUNT_ADAPTER = 'apps.base.auth.NoSignupAdapter'
# Match OAuth logins to admin-whitelisted users by email (Microsoft's Graph
# API does not flag emails as verified, so allauth's default match fails).
SOCIALACCOUNT_ADAPTER = 'apps.base.auth.WhitelistSocialAdapter'

SOCIALACCOUNT_AUTO_SIGNUP = False
SOCIALACCOUNT_EMAIL_AUTHENTICATION = True
SOCIALACCOUNT_EMAIL_AUTHENTICATION_AUTO_CONNECT = True
# MS 365 OAuth: environment credentials only. WhitelistSocialAdapter never
# consults database SocialApps, including when selecting callback endpoints.
# Do not publish an empty settings-backed APP: allauth would build a
# malformed Microsoft authorize request with no client_id.
_microsoft_provider_config = {}
if _ms_oauth_tenant:
    _microsoft_provider_config['TENANT'] = _ms_oauth_tenant
if _ms_oauth_client_id and _ms_oauth_secret:
    _microsoft_provider_config['APP'] = {
        'client_id': _ms_oauth_client_id,
        'secret': _ms_oauth_secret,
    }

SOCIALACCOUNT_PROVIDERS = {
    'microsoft': _microsoft_provider_config,
}

# --- django-axes -------------------------------------------------------------

AXES_ENABLED = not DEBUG
AXES_FAILURE_LIMIT = 5
AXES_COOLOFF_TIME = timedelta(minutes=30)
AXES_LOCKOUT_PARAMETERS = ['username', 'ip_address']
AXES_RESET_ON_SUCCESS = True

_axes_proxy_count = os.environ.get('AXES_IPWARE_PROXY_COUNT', '').strip()
if _axes_proxy_count:
    AXES_IPWARE_PROXY_COUNT = int(_axes_proxy_count)
_axes_proxy_order = os.environ.get('AXES_IPWARE_PROXY_ORDER', '').strip()
if _axes_proxy_order:
    AXES_IPWARE_PROXY_ORDER = _axes_proxy_order
_axes_proxy_trusted_ips = tuple(
    ip.strip() for ip in os.environ.get(
        'AXES_IPWARE_PROXY_TRUSTED_IPS', '',
    ).split(',') if ip.strip()
)
if _axes_proxy_trusted_ips:
    AXES_IPWARE_PROXY_TRUSTED_IPS = _axes_proxy_trusted_ips
_axes_meta_order = tuple(
    header.strip() for header in os.environ.get(
        'AXES_IPWARE_META_PRECEDENCE_ORDER', '',
    ).split(',') if header.strip()
)
if _axes_meta_order:
    AXES_IPWARE_META_PRECEDENCE_ORDER = _axes_meta_order

# --- Middleware --------------------------------------------------------------

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'allauth.account.middleware.AccountMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    'axes.middleware.AxesMiddleware',
    'simple_history.middleware.HistoryRequestMiddleware',
    'apps.base.middleware.CSPMiddleware',
    'apps.base.middleware.RateLimitMiddleware',
    'apps.base.middleware.RuntimeSnapshotMiddleware',
    'apps.base.middleware.NonceMiddleware',
    'apps.base.middleware.InputValidationMiddleware',
]

# --- URLs / WSGI -------------------------------------------------------------

ROOT_URLCONF = 'config.urls'
WSGI_APPLICATION = 'config.wsgi.application'

# --- Templates ---------------------------------------------------------------

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'apps.base.context_processors.strings',
            ],
        },
    },
]

# --- Database ----------------------------------------------------------------

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': DATA_DIR / 'db.sqlite3',
    }
}

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# --- I18n / L10n -------------------------------------------------------------

LANGUAGE_CODE = 'it'
TIME_ZONE = 'Europe/Rome'
USE_I18N = True
USE_TZ = True

# --- Static files ------------------------------------------------------------

STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'
