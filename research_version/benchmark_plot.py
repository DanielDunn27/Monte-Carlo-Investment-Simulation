#Imports modules needed to plot and find files

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

cpu_name = "Intel Core Ultra 7 270k Plus"
gpu_name = "NVIDIA GeForce RTX 5070 Ti OC"

#Locates the path for the results

results_path = (Path(__file__).resolve().parent.parent / "results" / "benchmarks")


#Locates the path for benchmarks

benchmark_path = results_path / "benchmark_results.csv"


#Locates the path for the charts and creates the path, creating parent files if not already created

charts_path = results_path / "charts"
charts_path.mkdir(parents=True, exist_ok=True)


#Reads the benchmark CSV file into a pandas dataframe

benchmark_data = pd.read_csv(benchmark_path)


#Groups benchmark results by the workload and calculates summarized statistics

summary = (benchmark_data.groupby(["simulations", "years"], as_index=False).agg(speedup_mean=("speedup", "mean"), speedup_std=("speedup", "std"), cpu_time_mean=("cpu_time_s", "mean"), cpu_time_std=("cpu_time_s", "std"), gpu_time_mean=("gpu_time_s", "mean"), gpu_time_std=("gpu_time_s", "std"), cpu_throughput_mean=("cpu_throughput", "mean"), cpu_throughput_std=("cpu_throughput", "std"), gpu_throughput_mean=("gpu_throughput", "mean"), gpu_throughput_std=("gpu_throughput", "std")).sort_values("simulations"))

x = summary["simulations"]



full_ticks = [10, 100, 1000, 10000, 1000000, 1000000, 2000000, 3000000, 4000000, 5000000, 6000000, 7000000, 8000000, 9000000, 10000000]

full_labels = ["10", "100", "1K", "10K", "100K", "1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M"]


large_mask = x >= 1000000
large = summary.loc[large_mask]
large_x = large["simulations"]


#Creates the chart for GPU speedup
plt.figure(figsize=(12, 6))

plt.errorbar(x, summary["speedup_mean"], yerr=summary["speedup_std"], marker="o", color="orange", capsize=4, label="Average GPU Speedup")

plt.xscale("log")
plt.xticks(full_ticks, full_labels, rotation=45)
plt.xlabel("Number of Simulations")
plt.ylabel("Average Speedup (x)")
plt.title(f"GPU Speedup ({gpu_name} vs {cpu_name}) - Full Range")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_speedup.png", dpi=300)
plt.close()



plt.figure(figsize=(12, 6))

plt.errorbar(large_x, large["speedup_mean"], yerr=large["speedup_std"], marker="o", color="orange", capsize=4, label="Average  GPU Speedup")

plt.xlim(1000000, 10000000)
plt.xticks(range(1000000, 10000001, 1000000), ["1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M"])
plt.xlabel("Number of Simulations")
plt.ylabel("Average Speedup (x)")
plt.title(f"GPU Speedup ({gpu_name} vs {cpu_name}) - 1M to 10M")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_speedup_large.png", dpi=300)
plt.close()





#Creates the chart for CPU vs GPU execution time

plt.figure(figsize=(12,6))

plt.errorbar(x, summary["cpu_time_mean"], yerr=summary["cpu_time_std"], marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_time_mean"], yerr=summary["gpu_time_std"], marker="o", capsize=4, label="GPU")

plt.xscale("log")
plt.xticks(full_ticks, full_labels, rotation=45)
plt.xlabel("Number of Simulations")
plt.ylabel("Average Execution Time (seconds)")
plt.title(f"CPU vs GPU Execution Time\n{cpu_name} vs {gpu_name} - Full Range")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_execution_time.png", dpi=300)
plt.close()


plt.figure(figsize=(12,6))

plt.errorbar(x, summary["cpu_time_mean"], yerr=summary["cpu_time_std"], marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_time_mean"], yerr=summary["gpu_time_std"], marker="o", capsize=4, label="GPU")

plt.xlim(1000000, 10000000)
plt.xticks(range(1000000, 10000001, 1000000), ["1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M"])
plt.xlabel("Number of Simulations")
plt.ylabel("Average Execution Time (seconds)")
plt.title(f"CPU vs GPU Execution Time\n{cpu_name} vs {gpu_name} - 1M to 10M")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_execution_time_large.png", dpi=300)
plt.close()


#Creates the chart for CPU vs GPU throughput
plt.figure(figsize=(12,6))

plt.errorbar(x, summary["cpu_throughput_mean"] / 1_000_000, yerr=summary["cpu_throughput_std"] / 1_000_000, marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_throughput_mean"] / 1_000_000, yerr=summary["gpu_throughput_std"] / 1_000_000, marker="o", capsize=4, label="GPU")

plt.xscale("log")
plt.xticks(full_ticks, full_labels, rotation=45)
plt.xlabel("Number of Simulations")
plt.ylabel("Average Throughput ( Millions of Simulations per Second)")
plt.title(f"CPU vs GPU Throughput\n{cpu_name} vs {gpu_name} - Full Range")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_throughput.png", dpi=300)
plt.close()



plt.figure(figsize=(12,6))

plt.errorbar(x, summary["cpu_throughput_mean"] / 1_000_000, yerr=summary["cpu_throughput_std"] / 1_000_000, marker="o", capsize=4, label="CPU")

plt.errorbar(x, summary["gpu_throughput_mean"] / 1_000_000, yerr=summary["gpu_throughput_std"] / 1_000_000, marker="o", capsize=4, label="GPU")

plt.xlim(1000000, 10000000)
plt.xticks(range(1000000, 10000001, 1000000), ["1M", "2M", "3M", "4M", "5M", "6M", "7M", "8M", "9M", "10M"])
plt.xlabel("Number of Simulations")
plt.ylabel("Average Throughput (Millions of Simulations per Second)")
plt.title(f"CPU vs GPU Throughput\n{cpu_name} vs {gpu_name} - 1M to 10M")
plt.grid(True)
plt.legend()
plt.tight_layout()

plt.savefig(charts_path / "research_throughput_large.png", dpi=300)
plt.close()

#Shows the charts and prints summarized benchmark results
plt.show()

print(f"\nAll research charts saved to: {charts_path}")

print("\nResearch Performance Summary:")
print(summary.to_string(index=False))
