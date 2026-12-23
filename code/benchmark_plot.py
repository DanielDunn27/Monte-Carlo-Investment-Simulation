import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


results_path = (Path(__file__).resolve().parent.parent / "results" / "benchmarks")

benchmark_path = results_path / "benchmark_results.csv"

charts_path = results_path / "charts"
charts_path.mkdir(parents=True, exist_ok=True)

benchmark_data = pd.read_csv(benchmark_path)

summary = (benchmark_data.groupby(["simulations", "years"], as_index=False).agg(speedup_mean=("speedup", "mean"), speedup_std=("speedup", "std"), cpu_time_mean=("cpu_time_s", "mean"), cpu_time_std=("cpu_time_s", "std"), gpu_time_mean=("gpu_time_s", "mean"), gpu_time_std=("gpu_time_s", "std"), cpu_throughput_mean=("cpu_throughput", "mean"), cpu_throughput_std=("cpu_throughput", "std"), gpu_throughput_mean=("gpu_throughput", "mean"), gpu_throughput_std=("gpu_throughput", "std")).sort_values("simulations"))

x = summary["simulations"]

plt.figure(figsize=(9, 5))

plt.errorbar(x, summary["speedup_mean"], yerr=summary["speedup_std"], marker="o", color="orange", capsize=4, label="Average GPU Speedup")

plt.xscale("log")
plt.xlabel("Number of Simulations")
plt.ylabel("Average Speedup (x)")
plt.title("GPU Speedup vs Number of Simulations")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_speedup.png", dpi=300)


plt.figure(figsize=(9,5))

plt.errorbar(x, summary["cpu_time_mean"], yerr=summary["cpu_time_std"], marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_time_mean"], yerr=summary["gpu_time_std"], marker="o", capsize=4, label="GPU")

plt.xscale("log")
plt.xlabel("Number of Simulations")
plt.ylabel("Average Execution Time (seconds)")
plt.title("CPU vs GPU Execution Time")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_execution_time.png", dpi=300)

plt.figure(figsize=(9,5))

plt.errorbar(x, summary["cpu_throughput_mean"], yerr=summary["cpu_throughput_std"], marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_throughput_mean"], yerr=summary["gpu_throughput_std"], marker="o", capsize=4, label="GPU")

plt.xscale("log")
plt.xlabel("Number of Simulations")
plt.ylabel("Average Throughput (simulations/second)")
plt.title("CPU vs GPU Throughput")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_throughput.png", dpi=300)


plt.show()

print(f"\nAll research charts saved to: {charts_path}")

print("\nResearch Performance Summary:")
print(summary.to_string(index=False))
