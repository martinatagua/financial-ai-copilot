#!/usr/bin/env bash
# Runs the test suite against ONE throwaway PostgreSQL 17 container, then removes that container.
#
#   bash tests/tools/run_isolated_pg_tests.sh            # RUNS=2 suite executions in one container
#   RUNS=1 bash tests/tools/run_isolated_pg_tests.sh     # a single execution
#   G135_PYTEST_ARGS="-q tests/integration" bash tests/tools/run_isolated_pg_tests.sh
#
# Isolation design (checked by the script before pytest and again after it):
#   * the write-ahead log is capped, so that two runs of the suite fit in the tmpfs;
#   * image postgres:17 from the local store (--pull never); data only in tmpfs; no volume and no
#     bind mount; a loopback port chosen by Docker (never 55432); a unique container name;
#     -c cluster_name=fac_isolated_test; a database and a user used only here.
#   * the password is random, never printed and never written to a file. It reaches the Docker
#     client through WSLENV during that single invocation only.
#   * the container is removed by its ID in a trap (also on errors and signals). No other
#     container, volume or image is ever touched: no prune, no volume removal, no compose down.
#   * pytest runs with every POSTGRES_*, PG* libpq variable, DATABASE_URL, WSLENV and Cohere
#     key removed, and with TEST_DATABASE_URL (the throwaway database) as its only database
#     setting.
#
# Docker CLI: docker.exe by default (Docker Desktop on Windows, used from WSL); override with
# DOCKER_BIN. This script never enables shell tracing: it would reveal the secret.
set -Eeuo pipefail
set +x

DOCKER="${DOCKER_BIN:-docker.exe}"
IMAGE="${G135_IMAGE:-postgres:17}"
RUNS="${RUNS:-2}"
DB_NAME="fac_g135_test"
DB_USER="fac_test_user"
CLUSTER_NAME="fac_isolated_test"
WORKING_CONTAINER="financial-ai-copilot-db-1"
WORKING_PORT="55432"
DATA_DIR="/var/lib/postgresql/data"
NAME="fac-g135-pg-$(date +%s)-${RANDOM}"
PYTEST_ARGS="${G135_PYTEST_ARGS:--q -rs}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

CID=""
CLEANED=0
PASSWORD=""
DSN=""

note() { printf '[g13.5] %s\n' "$*"; }
fail() { note "ERROR: $*"; exit 1; }
dk() { "${DOCKER}" "$@" | tr -d '\r'; }

# --- environment for the pytest process ---------------------------------------------------------
UNSET_ARGS=()
while IFS= read -r variable; do
  UNSET_ARGS+=(-u "${variable}")
done < <(compgen -e | grep -E '^(PG[A-Z_]*|POSTGRES_[A-Z_]*|DATABASE_URL|TEST_DATABASE_URL|WSLENV|COHERE_[A-Z_]*|CO_API_KEY)$' || true)

# --- baseline (names and IDs only) --------------------------------------------------------------
snapshot_containers() { dk ps -a --no-trunc --format '{{.ID}} {{.Names}}' | sort; }
snapshot_volumes() { dk volume ls -q | sort; }
working_state() {
  local id
  id="$(dk ps -a --no-trunc -q --filter "name=^/${WORKING_CONTAINER}\$" | head -n1)"
  [ -n "${id}" ] || { echo "absent"; return 0; }
  printf '%s %s %s\n' "${id}" \
    "$(dk inspect --format '{{.State.Status}} {{.State.Health.Status}} {{.State.StartedAt}}' "${id}")" \
    "$(dk port "${id}" 5432/tcp | head -n1)"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ "${CLEANED}" -eq 0 ]; then
    CLEANED=1
    if [ -z "${CID}" ]; then
      # `docker run` may have failed after creating the container: look it up by its exact
      # unique name AND our label, and then act on its ID only.
      CID="$(dk ps -a --no-trunc -q --filter "name=^/${NAME}\$" --filter "label=fac.phase=g13.5" | head -n1)"
    fi
    if [ -n "${CID}" ]; then
      "${DOCKER}" rm -f -v "${CID}" >/dev/null 2>&1 || note "WARNING: removal command failed"
      if [ -n "$(dk ps -a --no-trunc -q --filter "id=${CID}")" ]; then
        note "FAIL: the throwaway container still exists"
        rc=1
      else
        note "throwaway container removed (id ${CID:0:12})"
      fi
    fi
    if [ -n "${BASE_CONTAINERS+x}" ]; then
      [ "$(snapshot_containers)" = "${BASE_CONTAINERS}" ] \
        && note "containers identical to the baseline: yes" \
        || { note "containers identical to the baseline: NO"; rc=1; }
      [ "$(snapshot_volumes)" = "${BASE_VOLUMES}" ] \
        && note "volumes identical to the baseline: yes" \
        || { note "volumes identical to the baseline: NO"; rc=1; }
      AFTER_WORKING="$(working_state)"
      [ "${AFTER_WORKING}" = "${BEFORE_WORKING}" ] \
        && note "working container unchanged (same id, status, health, start time, port): yes" \
        || { note "working container unchanged: NO"; rc=1; }
      note "working container after : ${AFTER_WORKING%% *} ${AFTER_WORKING#* }"
    fi
  fi
  exit "${rc}"
}
trap cleanup EXIT INT TERM

# --- checks before anything is created ------------------------------------------------------------
dk version --format '{{.Server.Version}}' >/dev/null || fail "the Docker engine is not reachable"
[ -n "$(dk image ls -q "${IMAGE}")" ] || fail "image ${IMAGE} is not in the local store (no pull here)"
[ -z "$(dk ps -a -q --filter "name=^/${NAME}\$")" ] || fail "container name already in use"
BASE_CONTAINERS="$(snapshot_containers)"
BASE_VOLUMES="$(snapshot_volumes)"
BEFORE_WORKING="$(working_state)"
note "context: $(dk context ls --format '{{if .Current}}{{.Name}}{{end}}' | tr -d '\n')"
note "working container before: ${BEFORE_WORKING%% *} ${BEFORE_WORKING#* }"
note "containers before: $(printf '%s\n' "${BASE_CONTAINERS}" | grep -c .), volumes before: $(printf '%s\n' "${BASE_VOLUMES}" | grep -c .)"

PASSWORD="$(head -c 96 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 28)"
[ "${#PASSWORD}" -ge 24 ] || fail "could not generate a password"

# --- the throwaway container --------------------------------------------------------------------
CID="$(POSTGRES_PASSWORD="${PASSWORD}" WSLENV="POSTGRES_PASSWORD" \
  "${DOCKER}" run -d --pull never --name "${NAME}" --label fac.phase=g13.5 \
  -e POSTGRES_PASSWORD -e "POSTGRES_USER=${DB_USER}" -e "POSTGRES_DB=${DB_NAME}" \
  --tmpfs "${DATA_DIR}:rw,size=256m" --shm-size=128m \
  -p 127.0.0.1::5432 \
  "${IMAGE}" -c "cluster_name=${CLUSTER_NAME}" -c max_wal_size=64MB -c min_wal_size=32MB | tr -d '\r')"
[ -n "${CID}" ] && [[ "${CID}" =~ ^[0-9a-f]{64}$ ]] || fail "docker run did not return a container id"
note "created ${NAME} (id ${CID:0:12})"

PORT_LINE="$(dk port "${CID}" 5432/tcp | head -n1)"
PORT="${PORT_LINE##*:}"
[[ "${PORT_LINE}" == 127.0.0.1:* ]] || fail "the published address is not loopback"
[[ "${PORT}" =~ ^[0-9]+$ ]] || fail "no published port"
[ "${PORT}" != "${WORKING_PORT}" ] || fail "the published port is the working database's"
note "published address: 127.0.0.1:${PORT} (not ${WORKING_PORT})"

# tmpfs only; no named volume, no bind mount
MOUNTS="$(dk inspect --format '{{range .Mounts}}{{.Type}}:{{.Destination}} {{end}}' "${CID}")"
TMPFS="$(dk inspect --format '{{range $path, $opts := .HostConfig.Tmpfs}}{{$path}} {{end}}' "${CID}")"
BINDS="$(dk inspect --format '{{len .HostConfig.Binds}}' "${CID}")"
note "mounts: ${MOUNTS:-none}; HostConfig.Tmpfs: ${TMPFS}; HostConfig.Binds: ${BINDS}"
[[ " ${TMPFS} " == *" ${DATA_DIR} "* ]] || fail "no tmpfs mount on ${DATA_DIR}"
[ "${BINDS}" = "0" ] || fail "the container has bind mounts"
case " ${MOUNTS} " in *" volume:"* | *" bind:"*) fail "the container has a volume or a bind mount" ;; esac
# ``--tmpfs`` mounts are listed in HostConfig.Tmpfs, not in Mounts: Mounts must hold no volume and
# no bind (checked above), and the filesystem actually mounted on the data directory must be tmpfs.
DATA_FS="$("${DOCKER}" exec "${CID}" stat -f -c %T "${DATA_DIR}" | tr -d '\r')"
[ "${DATA_FS}" = "tmpfs" ] || fail "the data directory is not on tmpfs (${DATA_FS})"
note "data directory filesystem inside the container: ${DATA_FS}"

# wait for the final server (the initialisation server listens on the socket only)
READY=0
for _ in $(seq 1 90); do
  [ "$(dk inspect --format '{{.State.Running}}' "${CID}")" = "true" ] || fail "the container stopped"
  if "${DOCKER}" exec "${CID}" pg_isready -q -h 127.0.0.1 -U "${DB_USER}" -d "${DB_NAME}" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done
[ "${READY}" -eq 1 ] || fail "PostgreSQL did not become ready"

DSN="postgresql://${DB_USER}:${PASSWORD}@127.0.0.1:${PORT}/${DB_NAME}"

# the DSN must reach THIS server: same cluster_name and same postmaster start time
INSIDE="$("${DOCKER}" exec "${CID}" psql -U "${DB_USER}" -d "${DB_NAME}" -tA \
  -c "SELECT current_setting('cluster_name') || ' ' || date_part('epoch', pg_postmaster_start_time())::bigint" \
  | tr -d '\r')"
VIA_DSN="$(env "${UNSET_ARGS[@]}" PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never TEST_DATABASE_URL="${DSN}" \
  uv run --frozen python -B -c "
import os, psycopg
with psycopg.connect(os.environ['TEST_DATABASE_URL'], connect_timeout=5) as c:
    name = c.execute('SHOW cluster_name').fetchone()[0]
    start = c.execute('SELECT extract(epoch FROM pg_postmaster_start_time())::bigint').fetchone()[0]
    print(name, start, c.info.server_version)
")"
[ "${VIA_DSN%% *}" = "${CLUSTER_NAME}" ] || fail "cluster_name through the DSN is not ${CLUSTER_NAME}"
[ "${INSIDE}" = "${VIA_DSN% *}" ] || fail "the DSN does not reach the throwaway container"
note "cluster_name=${VIA_DSN%% *}; the DSN reaches the container (same postmaster start); server_version_num=${VIA_DSN##* }"

# --- the suite ----------------------------------------------------------------------------------
OVERALL=0
for run in $(seq 1 "${RUNS}"); do
  note "=== pytest run ${run}/${RUNS} ==="
  set +e
  # shellcheck disable=SC2086
  env "${UNSET_ARGS[@]}" PYTHONDONTWRITEBYTECODE=1 UV_PYTHON_DOWNLOADS=never TEST_DATABASE_URL="${DSN}" \
    uv run --frozen pytest -p no:cacheprovider ${PYTEST_ARGS}
  rc=$?
  set -e
  note "pytest run ${run} exit code: ${rc}"
  [ "${rc}" -eq 0 ] || OVERALL="${rc}"
done
exit "${OVERALL}"
