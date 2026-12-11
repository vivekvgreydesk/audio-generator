#!/usr/bin/env bash

api_pid=""
frontend_pid=""
python_bin="${PYTHON_BIN:-/home/gdiplserver2/miniforge3/bin/python3}"

cleanup() {
  trap - INT TERM EXIT
  if [[ -n "$frontend_pid" ]] && kill -0 "$frontend_pid" 2>/dev/null; then
    kill "$frontend_pid" 2>/dev/null || true
  fi
  if [[ -n "$api_pid" ]] && kill -0 "$api_pid" 2>/dev/null; then
    kill "$api_pid" 2>/dev/null || true
  fi
}

trap cleanup INT TERM EXIT

"$python_bin" -m uvicorn backend.main:app --host 127.0.0.1 --port 2121 &
api_pid=$!

npm --prefix frontend run dev &
frontend_pid=$!

wait "$frontend_pid"
exit_code=$?
cleanup
exit "$exit_code"
