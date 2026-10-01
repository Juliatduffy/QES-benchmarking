#!/bin/bash
# Print node topology / memory-policy facts relevant to benchmarking.
echo "host: $(hostname)  $(date --iso-8601=seconds)"
lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|NUMA|L1d|L2|L3|Flags" | sed 's/^\(Flags:\s*\).*\(avx512f\).*/\1... avx512f present .../'
lscpu | grep -q avx512f || echo "Flags: no avx512f"
numactl -H | head -12
echo "kernel.numa_balancing = $(cat /proc/sys/kernel/numa_balancing)"
echo "THP enabled: $(cat /sys/kernel/mm/transparent_hugepage/enabled)  defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
dmidecode -t memory 2>/dev/null | grep -m3 -E "Configured Memory Speed|Speed:" || echo "(dmidecode not permitted)"
