import time
import cupy as cp
import sim_cu
import sim_num
import csv
from pathlib import Path
from datetime import datetime
import psutil
import threading
import gc
import pandas as pd
import matplotlib.pyplot as plt



class MemoryMonitor:
    def __init__(self, interval=0.01, gpu=False):
        self.process = psutil.Process()
        self.interval = interval
        self.gpu = gpu
        self.stop_event = threading.Event()

        self.peak_ram = 0
        self.peak_vram = 0
        self.peak_cupy_active = 0
        self.peak_cupy_reserved = 0

    def sample_memory(self):
        ram = self.process.memory_info().rss
        self.peak_ram = max(self.peak_ram, ram)

        if self.gpu:
            free_vram, total_vram = cp.cuda.runtime.memGetInfo()
            vram = total_vram - free_vram

            pool = cp.get_default_memory_pool()
            active = pool.used_bytes()
            reserved = pool.total_bytes()

            self.peak_vram = max(self.peak_vram, vram)
            self.peak_cupy_active = max(self.peak_cupy_active, active)
            self.peak_cupy_reserved = max(self.peak_cupy_reserved, reserved)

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

        results = {"Peak RAM Usage (GB)": self.peak_ram / 1024**3}

        if self.gpu:
            results.update({"Peak Device VRAM Usage (GB)": self.peak_vram / 1024**3, "Peak CuPy Active Memory (GB)": self.peak_cupy_active / 1024**3, "Peak CuPy reserved Memory (GB)": self.peak_cupy_reserved / 1024**3})

        return results


def measure_memory(run_function, gpu=False):

    if gpu:
        cp.cuda.Stream.null.synchronize()

    baseline_ram = psutil.Process().memory_info().rss

    if gpu:
        free_vram, total_vram = cp.cuda.runtime.memGetInfo()
        baseline_vram = total_vram - free_vram


    monitor = MemoryMonitor(gpu=gpu)
    monitor.start()

    result = run_function()

    if gpu:
        cp.cuda.Stream.null.synchronize()

    peaks = monitor.stop()

    after_ram = psutil.Process().memory_info().rss

    memory_results = {"Baseline RAM Usage (GB)": baseline_ram / 1024**3, "After RAM Usage (GB)": after_ram / 1024**3, **peaks}

    if gpu:
        free_vram, total_vram = cp.cuda.runtime.memGetInfo()
        after_vram = total_vram - free_vram

        memory_results["Baseline Device VRAM Usage (GB)"] = baseline_vram / 1024**3
        memory_results["After Device VRAM Usage (GB)"] = after_vram / 1024**3

    return result, memory_results

run = input("Do you want to run a simulation benchmark test? (yes/no) ").lower()
initial = float(input("What is your initial investment amount? "))
rate = float(input("What is your annual interest rate? ")) * 0.01
sd = float(input("What is the estimated standard deviation of the returns? "))
years = int(input("How many years are you investing? "))
simulations = int(input("How many simulations do you want to run? "))
trials = int(input("How many trials do you want to run of each? "))
sim =  "no"



while run == "yes" or sim == "same" or sim == "different" or sim == "run":
    if sim == "different":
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

    def run_cpu_simulation():
        cpu_returns = sim_num.run_simulation(rate, sd, years, simulations)
        cpu_final_values = sim_num.calculate_final_values(initial,cpu_returns)
        return cpu_final_values

    def run_gpu_simulation():
        gpu_returns = sim_cu.run_simulation_gpu(rate, sd, years, simulations)
        gpu_final_values = sim_cu.calculate_final_values_gpu(initial, gpu_returns)
        return gpu_final_values


    #Previous cpu and gpu returns and values
    #cpu_returns = sim_num.run_simulation(rate, sd, years, simulations)
    #cpu_final_values = sim_num.calculate_final_values(initial, cpu_returns)

    #gpu_returns = sim_cu.run_simulation_gpu(rate, sd, years, simulations)
    #gpu_final_values = sim_cu.calculate_final_values_gpu(initial, gpu_returns)



    print("\nMeasuring CPU Memory Usage...")
    cpu_result, cpu_memory = measure_memory(run_cpu_simulation)

    del cpu_result
    gc.collect()


    print("\nMeasuring GPU Memory Usage...")
    gpu_result, gpu_memory = measure_memory(run_gpu_simulation, gpu=True)

    del gpu_result
    gc.collect()


    print("\nCPU Memory Results")
    for name, value in cpu_memory.items():
        print(f"{name}: {value:.3f} GB")

    print("\nGPU Memory Results")
    for name, value in gpu_memory.items():
        print(f"{name}: {value:.3f} GB")


    memory_output_path = (Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "memory_results.csv")
    memory_output_path.parent.mkdir(parents=True, exist_ok=True)

    memory_rows = [{"run_id": run_id, "simulations": simulations, "years": years, "implementation": "CPU", **cpu_memory}, {"run_id": run_id, "simulations": simulations, "years": years, "implementation": "GPU", **gpu_memory}]


    memory_fieldnames = list(dict.fromkeys(key for row in memory_rows for key in row))

    memory_file_exists = (memory_output_path.exists() and memory_output_path.stat().st_size > 0)

    with open(memory_output_path, "a", newline="") as file: 
        writer = csv.DictWriter(file, fieldnames=memory_fieldnames)
        
        if not memory_file_exists:
            writer.writeheader()

        writer.writerows(memory_rows)

    print(f"\nMemory benchmark results saved to {memory_output_path}")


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


    benchmark_path = Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "benchmark_results.csv"

    memory_path = Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "memory_results.csv"

    benchmark_data = pd.read_csv(benchmark_path)
    memory_data = pd.read_csv(memory_path)


    gpu_times = benchmark_data["gpu_time_s"]
    speedups = benchmark_data["speedup"]

    print("\nCSV Columns:")
    print(benchmark_data.columns.tolist())

    print("\nFirst 10 Benchmark Rows:")
    print(benchmark_data[
    ["simulations", "trials", "cpu_time_s",
     "gpu_time_s", "speedup"]
    ].head(10).to_string(index=False))

    print("\nSpeedup Statistics:")
    print(benchmark_data["speedup"].describe())


    speedup_summary = (
    benchmark_data
    .groupby(["run_id", "simulations", "years"], as_index=False)
    .agg({"speedup": "mean"})
    .sort_values("simulations")
    )

    #plt.figure(figsize=(9, 5))


    #for run_id, group in speedup_summary.groupby("run_id"):
        #plt.plot(group["simulations"], group["speedup"], marker="o",label=f"Run {run_id}")


    #plt.xlabel("Number of Simulations")
    #plt.ylabel("Average Speedup (x)")
    #plt.title("GPU Speedup vs Number of Simulations")
    #plt.grid(True)
    #plt.legend()
    #plt.tight_layout()

    #plt.savefig("speedup_chart.png", dpi=300)
    #plt.show()



    run = "no"
    sim = "no"
    import subprocess
    import sys

    plot_script = Path(__file__).resolve().parent / "benchmark_plot.py"

    print("\nGenerating research charts...")

    print("Plot script path:", plot_script)
    print("Does file exist?", plot_script.exists())

    subprocess.run([sys.executable, str(plot_script)], check=True)

    sim = input("Would you like to run another simulation? (same/different/no) ").lower()
    #sim = input("Would you like to run another simulation? (same/different/no) ").lower()



    #print(benchmark_data.head(10).to_string(index=False))
    #print(benchmark_data.tail(10).to_string(index=False))



    #plt.figure(figsize=(9,5))

    #plt.plot(benchmark_data["trials"], benchmark_data["speedup"], marker="o", label="GPU Speedup")

    #plt.xlabel("Trial")
    #plt.ylabel("Speedup (x)")
    #plt.title("GPU Speedup for Benchmark Trials")

    #plt.grid(True)
    #plt.legend()

    #plt.savefig("speedup_chart.png", dpi=300)
    #plt.show()


    #print(f"\nBenchmark results saved to {output_path}")
    #run = "no"
    #sim = "no"
    #sim = input("Would you like to run another simulation? (same/different/no) ").lower()



   


