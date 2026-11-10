Ubuntu USB run of 9-10 Nov 2026 (v0.2.0). Accuracy, CPU-seconds, wall time and the
CodeCarbon figures are valid. The RAPL figures (rapl_kwh_gross / rapl_kwh_net, idle_watts)
are NOT: v0.2.0 added every top-level "intel-rapl:N" zone, which on this laptop likely
includes "psys" (whole platform, which already contains the package) as well as the
package. Superseded by the v0.2.1 rerun in results/i3-1115g4-ubuntu/.
