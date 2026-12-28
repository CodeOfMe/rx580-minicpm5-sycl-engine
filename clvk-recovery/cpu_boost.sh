#!/usr/bin/env bash
# Keep the four physical cores used by the engine (logical CPUs 0-3) out of
# their low 0.8 GHz P-state using lowest-priority idle spinners.  The engine's
# own pinned threads preempt them immediately, while the CPU stays at max
# turbo and the GPU sees no long host-side idle gaps (which also keeps the
# RX 580 memory clock at its high 1500 MHz DPM state).
# Usage: source cpu_boost.sh; start_cpu_boost; ... ; stop_cpu_boost
# or set CPU_BOOST=0 to disable.
_cpu_boost_pids=()

start_cpu_boost() {
    [ "${CPU_BOOST:-1}" = "1" ] || return 0
    for c in 0 1 2 3; do
        if command -v taskset >/dev/null 2>&1; then
            taskset -c "$c" nice -n 19 sh -c 'while :; do :; done' &
        else
            nice -n 19 sh -c 'while :; do :; done' &
        fi
        _cpu_boost_pids+=("$!")
    done
}

stop_cpu_boost() {
    for p in "${_cpu_boost_pids[@]}"; do
        kill "$p" 2>/dev/null || true
    done
    _cpu_boost_pids=()
}
