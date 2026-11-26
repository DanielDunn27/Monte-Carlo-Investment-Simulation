import time
import cupy as cp
import sim_cu
import sim_num
import csv
from pathlib import Path
from datetime import datetime


initial = float(input("What is your initial investment amount? "))
rate = float(input("What is your annual interest rate? ")) * 0.01
sd = float(input("What is the estimated standard deviation of the returns? "))
years = int(input("How many years are you investing? "))
simulations = int(input("How many simulations do you want to run? "))
trials = int(input("How many trials do you want to run of each? "))

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

warmup_simulations = 1000

cpu_warmup = sim_num.run_simulation(rate, sd, years, warmup_simulations)
cpu_warmup_values = sim_num.calculate_final_values(initial, cpu_warmup)
gpu_warmup = sim_cu.run_simulation_gpu(rate, sd, years, warmup_simulations)
gpu_warmup_values = sim_cu.calculate_final_values_gpu(initial, gpu_warmup)

cp.cuda.Stream.null.synchronize()

results = []

for trial in range(1, trials + 1):
    start_time = time.perf_counter()
    cpu_returns = sim_num.run_simulation(rate, sd, years, simulations)
    cpu_final_values  = sim_num.calculate_final_values(initial, cpu_returns)
    end_time = time.perf_counter()
    cpu_time = end_time  -  start_time

    cp.cuda.Stream.null.synchronize()

    start_time = time.perf_counter()
    gpu_returns = sim_cu.run_simulation_gpu(rate, sd, years, simulations)
    gpu_final_values = sim_cu.calculate_final_values_gpu(initial, gpu_returns)
    cp.cuda.Stream.null.synchronize()
    end_time = time.perf_counter()
    gpu_time = end_time - start_time

    speedup = cpu_time / gpu_time

    print(f"\nTrial {trial}")
    print(f"CPU Time: {cpu_time:.4f} seconds")
    print(f"GPU Time: {gpu_time:.4f} seconds")
    print(f"Speedup: {speedup:.2f}x")

    results.append({"run_id": run_id, "simulations": simulations, "years": years, "trials": trial, "cpu_time_s": cpu_time, "gpu_time_s": gpu_time, "speedup": speedup})


average_speedup = sum(row["speedup"] for row in results) /  len(results)
print(f"\nAverage Speedup: {average_speedup:.2f}x")

output_path = output_path = Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "benchmark_results.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

fieldnames = ["run_id", "simulations", "years", "trials", "cpu_time_s", "gpu_time_s", "speedup"]

file_exists = output_path.exists() and output_path.stat().st_size > 0
with open(output_path, "a",  newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()

    writer.writerows(results)


print(f"\nBenchmark results saved to {output_path}")
