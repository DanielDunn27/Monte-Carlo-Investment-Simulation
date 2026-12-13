import time
import cupy as cp
import sim_cu
import sim_num
import csv
from pathlib import Path
from datetime import datetime
import psutil
import threading


class MemoryMonitor:
    def __init__(self, interval=0.01):
        self.process = psutil.Process()
        self.interval = interval
        self.stop_event = threading.Event()

        self.peak_ram = 0
        self.peak_vram = 0

    def sample_memory(self):
        ram = self.process.memory_info().rss

        free_vram, total_vram = cp.cuda.runtime.memGetInfo()
        vram = total_vram - free_vram

        self.peak_ram = max(self.peak_ram, ram)
        self.peak_vram = max(self.peak_vram, vram)

    def monitor(self):
        while not self.stop_event.is_set():
            self.sample_memory()
            self.stop_event.wait(self.interval)

    def start(self):
        self.sample_memory()

        self.thread = threading.Thread(target=self.monitor)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join()

        self.sample_memory()

        return {"Peak Ram Usage (GB)": self.peak_ram / 1024**3, "Peak VRAM Usage (GB)": self.peak_vram / 1024**3}


def measure_memory(run_function, gpu=False):

    baseline_ram = psutil.Process().memory_info().rss

    free_vram, total_vram = cp.cuda.runtime.memGetInfo()
    baseline_vram = total_vram - free_vram

    monitor = MemoryMonitor()
    monitor.start()

    result = run_function()

    if gpu:
        cp.cuda.Stream.null.synchronize()

    peaks = monitor.stop()

    after_ram = psutil.Process().memory_info().rss

    free_vram, total_vram = cp.cuda.runtime.memGetInfo()
    after_vram = total_vram - free_vram

    return result, {"Baseline Ram Usage (GB)": baseline_ram / 1024**3, "After Ram usage (GB)": after_ram / 1024**3, "Peak Ram Usage (GB)": peaks["Peak Ram Usage (GB)"], "Baseline VRAM Usage (GB)": baseline_vram / 1024**3, "After VRAM Usage (GB)": after_vram / 1024**3, "Peak VRAM Usage (GB)": peaks["Peak VRAM Usage (GB)"]}



initial = float(input("What is your initial investment amount? "))
rate = float(input("What is your annual interest rate? ")) * 0.01
sd = float(input("What is the estimated standard deviation of the returns? "))
years = int(input("How many years are you investing? "))
simulations = int(input("How many simulations do you want to run? "))
trials = int(input("How many trials do you want to run of each? "))






run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

#warmup_simulations = simulations

#cpu_warmup = sim_num.run_simulation(rate, sd, years, warmup_simulations)
#cpu_warmup_values = sim_num.calculate_final_values(initial, cpu_warmup)
#gpu_warmup = sim_cu.run_simulation_gpu(rate, sd, years, warmup_simulations)
#gpu_warmup_values = sim_cu.calculate_final_values_gpu(initial, gpu_warmup)

#Improved warmup simulations below (more accurate results)

cpu_returns = sim_num.run_simulation(rate, sd, years, simulations)
cpu_final_values = sim_num.calculate_final_values(initial, cpu_returns)

gpu_returns = sim_cu.run_simulation_gpu(rate, sd, years, simulations)
gpu_final_values = sim_cu.calculate_final_values_gpu(initial, gpu_returns)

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

    cpu_throughput = simulations / cpu_time
    gpu_throughput = simulations / gpu_time

    throughput_speedup = gpu_throughput / cpu_throughput

    print(f"\nTrial {trial}")
    print(f"CPU Time: {cpu_time:.4f} seconds")
    print(f"GPU Time: {gpu_time:.4f} seconds")
    print(f"Speedup: {speedup:.2f}x")
    print(f"CPU Throughput: {cpu_throughput:,.0f} simulations per second")
    print(f"GPU Throughput: {gpu_throughput:,.0f} simulations per second")
    print(f"Throughput Speedup: {throughput_speedup:.2f}x")
    results.append({"run_id": run_id, "simulations": simulations, "years": years, "trials": trial, "cpu_time_s": cpu_time, "gpu_time_s": gpu_time, "speedup": speedup, "cpu_throughput": cpu_throughput, "gpu_throughput": gpu_throughput, "throughput_speedup": throughput_speedup})

average_cpu_throughput = sum(row["cpu_throughput"] for row in results) / len(results)
average_gpu_throughput = sum(row["gpu_throughput"] for row in results) / len(results)
average_throughput_speedup = sum(row["throughput_speedup"] for row in results) / len(results)
average_speedup = sum(row["speedup"] for row in results) /  len(results)

print(f"\nAverage Speedup: {average_speedup:.2f}x")
print(f"Average CPU Throughput: {average_cpu_throughput:,.0f} simulations per second")
print(f"Average GPU Throughput: {average_gpu_throughput:,.0f} simulations per second")
print(f"Average Throughput Speedup: {average_throughput_speedup:.2f}x")


output_path = Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "benchmark_results.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

fieldnames = ["run_id", "simulations", "years", "trials", "cpu_time_s", "gpu_time_s", "speedup", "cpu_throughput", "gpu_throughput", "throughput_speedup"]

file_exists = output_path.exists() and output_path.stat().st_size > 0
with open(output_path, "a",  newline="") as file:
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    if not file_exists:
        writer.writeheader()

    writer.writerows(results)


print(f"\nBenchmark results saved to {output_path}")
