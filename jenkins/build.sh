#!/usr/bin/env bash
# Jenkins "Execute shell" build step for the pdc-a2 Freestyle job.
# Retrains the Food-101 model on Kaggle when a push adds/changes a batch in data/,
# then deploys the new model only if its test accuracy beats the running app's.
#
# Credentials come from Jenkins (Credentials Binding), never from this file:
#   KAGGLE_API_TOKEN               <- secret text  "kaggle-api-token"
#   DOCKERHUB_USER/DOCKERHUB_TOKEN <- username/pw  "dockerhub"
set -euo pipefail

KAGGLE_USER="taciturn2021"
KERNEL_ID="${KAGGLE_USER}/pdc-a2-food101-train"
BATCH_DS="${KAGGLE_USER}/pdc-a2-batches"
CKPT_DS="${KAGGLE_USER}/pdc-a2-checkpoint"
IMAGE="mabdullah234/fa23-bcs-108-food101"
APP_NAME="food-app"
APP_URL="${APP_URL:-http://food-app:8000}"   # app container on the same Docker network
APP_PORT_BIND="127.0.0.1:8001"                # host port; public access via Cloudflare tunnel
APP_NETWORK="jenkins-net"
KAGGLE_TIMEOUT_MIN=720      # wait up to 12 h while the Kaggle run is queued or running (instructor update, 9 Dec); fail only on a Kaggle error
QUEUE_REPUSH_MIN=3          # Kaggle sometimes leaves GPU runs stuck in "queued": re-push after this
MAX_REPUSHES=6

BUILD_NUMBER="${BUILD_NUMBER:-0}"
WORKSPACE="${WORKSPACE:-$(pwd)}"
WORK="${WORKSPACE}/.pipeline"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
retry() {  # retry transient Kaggle/Docker API failures (e.g. HTTP 429) with back-off
    local n=0
    until "$@"; do
        n=$((n + 1)); [ "$n" -ge 4 ] && return 1
        log "attempt $n failed, retrying in $((30 * n))s: $1 $2 $3"; sleep $((30 * n))
    done
}

rm -rf "$WORK" && mkdir -p "$WORK"
: "${KAGGLE_API_TOKEN:?KAGGLE_API_TOKEN not set (Jenkins credential kaggle-api-token)}"
export KAGGLE_API_TOKEN

# --------------------------------------------------------------------------- (1) batch
log "Commit: $(git log -1 --format='%h %s (%an)')"
BATCH_FILE=""
if git rev-parse -q --verify HEAD~1 >/dev/null; then
    BATCH_FILE="$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' | sort -V | tail -n 1 || true)"
fi
if [ -z "$BATCH_FILE" ]; then
    log "No batch file added or changed in data/ by the latest commit - nothing to do."
    exit 0
fi
BATCH_NAME="$(basename "$BATCH_FILE" .csv)"
log "New batch: $BATCH_FILE ($(($(wc -l < "$BATCH_FILE") - 1)) rows)"

wait_dataset_ready() {  # $1 = dataset ref
    local status=""
    for _ in $(seq 1 60); do
        status="$(kaggle datasets status "$1" 2>&1 | tail -n 1 | tr -d '[:space:]' || true)"
        [ "$status" = "ready" ] && { log "Dataset $1 is ready"; return 0; }
        sleep 10
    done
    log "dataset $1 not ready after 10 min (last status: $status)"
    return 1
}

mkdir -p "$WORK/batch"
cp "$BATCH_FILE" "$WORK/batch/"
cat > "$WORK/batch/dataset-metadata.json" <<EOF
{"id": "${BATCH_DS}", "title": "pdc-a2-batches", "licenses": [{"name": "CC0-1.0"}]}
EOF
log "Uploading $BATCH_NAME as a new version of $BATCH_DS"
retry kaggle datasets version -p "$WORK/batch" -m "${BATCH_NAME} (Jenkins build #${BUILD_NUMBER})" -q \
    || die "could not upload the batch to Kaggle"
sleep 15
wait_dataset_ready "$BATCH_DS" || die "batch dataset upload did not become ready"

# --------------------------------------------------------------------------- (2) retrain
push_kernel() {  # $1 = kernel id
    rm -rf "$WORK/kernel" && cp -r kaggle "$WORK/kernel"
    jq --arg id "$1" --arg t "${1#*/}" '.id=$id | .title=$t' kaggle/kernel-metadata.json > "$WORK/kernel/kernel-metadata.json"
    log "kaggle kernels push -p kaggle/ (as $1, accelerator NvidiaTeslaT4 = GPU T4 x2)"
    retry kaggle kernels push -p "$WORK/kernel" --accelerator NvidiaTeslaT4 || die "kaggle kernels push failed"
}

ACTIVE_ID="$KERNEL_ID"
push_kernel "$ACTIVE_ID"
START=$(date +%s); QSTART=$START; REPUSHES=0; LAST=""

# --------------------------------------------------------------------------- (3) poll
while :; do
    STATUS="$(kaggle kernels status "$ACTIVE_ID" 2>&1 | tail -n 1 || true)"  # tolerate transient API errors
    [ "$STATUS" != "$LAST" ] && log "$STATUS" && LAST="$STATUS"
    case "$STATUS" in
        *KernelWorkerStatus.COMPLETE*) break ;;
        *KernelWorkerStatus.ERROR*|*KernelWorkerStatus.CANCEL*)
            kaggle kernels logs "$ACTIVE_ID" 2>/dev/null | tail -c 3000 || true
            die "Kaggle run failed: $STATUS" ;;
    esac
    NOW=$(date +%s)
    if [ $((NOW - START)) -ge $((KAGGLE_TIMEOUT_MIN * 60)) ]; then
        log "Kaggle run did not finish within ${KAGGLE_TIMEOUT_MIN} minutes."
        echo "model rejected (no new model: Kaggle retrain timed out; running app left unchanged)"
        exit 0
    fi
    if echo "$STATUS" | grep -q 'KernelWorkerStatus.QUEUED' && [ $((NOW - QSTART)) -ge $((QUEUE_REPUSH_MIN * 60)) ] \
            && [ "$REPUSHES" -lt "$MAX_REPUSHES" ]; then
        PREV_ID="$ACTIVE_ID"
        REPUSHES=$((REPUSHES + 1))
        ACTIVE_ID="${KERNEL_ID}-r${REPUSHES}"
        log "Still queued after ${QUEUE_REPUSH_MIN} min (known Kaggle T4 queue stall): re-pushing as $ACTIVE_ID"
        # Deleting a kernel is Kaggle's only way to cancel its queued run, so cancel the stuck
        # re-push before starting the next one. The main kernel is never deleted: it holds the
        # version history of the first training run.
        if [ "$PREV_ID" != "$KERNEL_ID" ]; then
            log "Cancelling stuck run $PREV_ID"
            kaggle kernels delete "$PREV_ID" -y >/dev/null 2>&1 || true
        fi
        kaggle kernels delete "$ACTIVE_ID" -y >/dev/null 2>&1 || true   # leftover from an earlier build
        push_kernel "$ACTIVE_ID"
        QSTART=$(date +%s); LAST=""
    fi
    sleep 30
done
log "Kaggle run finished in $(( ($(date +%s) - START) / 60 )) min"

# --------------------------------------------------------------------------- (4) download
mkdir -p "$WORK/out"
retry kaggle kernels output "$ACTIVE_ID" -p "$WORK/out" -q || die "could not download the kernel output"
[ -s "$WORK/out/model.pt" ] && [ -s "$WORK/out/metrics.json" ] || die "model.pt/metrics.json missing from kernel output"
log "New model metrics:"; cat "$WORK/out/metrics.json"; echo
NEW_ACC="$(jq -r '.accuracy' "$WORK/out/metrics.json")"
[ "$(jq -r '.trained_on_batch' "$WORK/out/metrics.json")" = "$BATCH_NAME" ] || die "kernel trained on a different batch than $BATCH_NAME"

# --------------------------------------------------------------------------- gate
CUR_ACC="$(curl -fsS --max-time 15 "$APP_URL/accuracy" 2>/dev/null | jq -r '.accuracy // 0' 2>/dev/null || true)"
[[ "$CUR_ACC" =~ ^[0-9.]+$ ]] || CUR_ACC=0
log "Accuracy: new=$NEW_ACC running=$CUR_ACC"
if ! awk -v n="$NEW_ACC" -v c="$CUR_ACC" 'BEGIN { exit !(n > c) }'; then
    echo "model rejected (new accuracy $NEW_ACC is not better than running $CUR_ACC)"
    exit 0
fi

# --------------------------------------------------------------------------- deploy
VERSION="build-${BUILD_NUMBER}"
jq --arg v "$VERSION" '.model_version=$v' "$WORK/out/metrics.json" > "$WORK/metrics.json"
rm -rf model && mkdir -p model
cp "$WORK/out/model.pt" model/model.pt
cp "$WORK/metrics.json" model/metrics.json

: "${DOCKERHUB_USER:?}" "${DOCKERHUB_TOKEN:?}"
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin >/dev/null
trap 'docker logout >/dev/null 2>&1 || true' EXIT
log "docker build $IMAGE:$VERSION"
docker build -t "$IMAGE:$VERSION" -t "$IMAGE:latest" .

# Health-check the new image before publishing anything, so a broken image can never reach
# Docker Hub or replace the running app. If it fails, nothing has changed yet: reject.
CANDIDATE="${APP_NAME}-candidate"
docker rm -f "$CANDIDATE" >/dev/null 2>&1 || true
docker run -d --name "$CANDIDATE" --network "$APP_NETWORK" "$IMAGE:$VERSION" >/dev/null
CAND_OK=""
for _ in $(seq 1 40); do
    CV="$(curl -fsS --max-time 5 "http://${CANDIDATE}:8000/accuracy" 2>/dev/null | jq -r '.model_version' 2>/dev/null || true)"
    [ "$CV" = "$VERSION" ] && { CAND_OK=1; break; }
    sleep 3
done
docker rm -f "$CANDIDATE" >/dev/null 2>&1 || true
if [ -z "$CAND_OK" ]; then
    echo "model rejected (new image failed its health check before publishing; running app left unchanged)"
    exit 0
fi
log "New image passed its health check"

retry docker push "$IMAGE:$VERSION" || die "docker push failed"
retry docker push "$IMAGE:latest" || die "docker push failed"

log "Replacing running container $APP_NAME"
PREV_IMAGE="$(docker inspect -f '{{.Config.Image}}' "$APP_NAME" 2>/dev/null || true)"
docker rm -f "$APP_NAME" >/dev/null 2>&1 || true
docker run -d --restart always --name "$APP_NAME" --network "$APP_NETWORK" \
    -p "${APP_PORT_BIND}:8000" "$IMAGE:$VERSION"
for _ in $(seq 1 60); do
    SERVED="$(curl -fsS --max-time 5 "$APP_URL/accuracy" 2>/dev/null | jq -r '.model_version' 2>/dev/null || true)"
    [ "$SERVED" = "$VERSION" ] && break
    sleep 3
done
if [ "$SERVED" != "$VERSION" ]; then
    log "New container did not come up serving $VERSION"
    if [ -n "$PREV_IMAGE" ]; then
        log "Restoring the previous container ($PREV_IMAGE)"
        docker rm -f "$APP_NAME" >/dev/null 2>&1 || true
        docker run -d --restart always --name "$APP_NAME" --network "$APP_NETWORK" \
            -p "${APP_PORT_BIND}:8000" "$PREV_IMAGE" >/dev/null || true
    fi
    die "deploy of $VERSION failed after publishing; previous container restored"
fi
curl -fsS "$APP_URL/accuracy"; echo
echo "model deployed ($VERSION, accuracy $NEW_ACC > $CUR_ACC)"

# Save the deployed model as the next checkpoint (after deploying, so a Kaggle upload
# hiccup can never leave the app and Docker Hub out of step).
mkdir -p "$WORK/ckpt"
cp model/model.pt model/metrics.json train.txt test.txt "$WORK/ckpt/"
cat > "$WORK/ckpt/dataset-metadata.json" <<EOF
{"id": "${CKPT_DS}", "title": "pdc-a2-checkpoint", "licenses": [{"name": "CC0-1.0"}]}
EOF
log "Uploading model.pt as a new version of $CKPT_DS"
if retry kaggle datasets version -p "$WORK/ckpt" -m "$VERSION (acc $NEW_ACC)" -q; then
    sleep 15; wait_dataset_ready "$CKPT_DS" || log "WARNING: checkpoint dataset not confirmed ready"
else
    log "WARNING: checkpoint upload failed; the next retrain would start from the previous checkpoint"
fi
