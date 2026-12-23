#Adds all of the modules needed to benchmark, plot, etc.

import time
import cupy as cp
import sim_cu
import sim_num
import csv
from pathlib import Path
from datetime import datetime
import subprocess
import sys


#Asks for user inputs for investment parameters for the benchmarking simulation

run = input("Do you want to run a simulation benchmark test? (yes/no) ").lower()



while run != "yes" and run != "no":
    print("Error: Answer must be yes or no.")
    run = input("Do you want to run a simulation benchmark test?) (yes/no) ").lower()


    if run == "yes":
        break
    elif run == "no": 
        sys.exit()


if run == "yes":
    initial = float(input("What is your initial investment amount? "))
    rate = float(input("What is your annual interest rate? "))
    sd = float(input("What is the estimated standard deviation of the returns? "))
    years = int(input("How many years are you investing? "))
    simulations = int(input("How many simulations do you want to run? "))
    trials = int(input("How many trials do you want to run of each? "))
    sim =  "no"
else:
    sys.exit()


#Allows the user to repeat the benchmarking process if the user inputs meet the conditions

while run == "yes" or sim == "same" or sim == "different":

    #Gives the user a place to input new conditions if they want to change the simulation

    if sim == "different":
        initial = float(input("What is your initial investment amount? "))
        rate = float(input("What is your annual interest rate? "))
        sd = float(input("What is the estimated standard deviation of the returns? "))
        years = int(input("How many years are you investing? "))
        simulations = int(input("How many simulations do you want to run? "))
        trials = int(input("How many trials do you want to run of each? "))




    #Creates an ID with the specific time the code is ran to separate each benchmark run

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")


    #Runs simulation warmups and gets their vlaues to help prevent initialization overhead and initial setup issues

    print("\nRunning CPU and GPU warmups...")

    cpu_warmup =  sim_num.run_simulation(rate, sd, years, simulations)
    cpu_warmup_values = sim_num.calculate_final_values(initial, cpu_warmup)

    gpu_warmup =  sim_cu.run_simulation_gpu(rate, sd,  years, simulations)
    gpu_warmup_values = sim_cu.calculate_final_values_gpu(initial, gpu_warmup)


    #Waits for the GPU to finish warmup simulations before continuing and deleting the warmup values

    cp.cuda.Stream.null.synchronize()

    del cpu_warmup, cpu_warmup_values
    del gpu_warmup, gpu_warmup_values


    #Creates an empty list to store a dictonary of measurements from each trial

    results = []

    #Runs the CPU and GPU simulations the number of times the user inputs for trials, documenting their time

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


        #Finds the CPU to GPU speedup and calculates the throughput for both implmentations

        speedup = cpu_time / gpu_time

        cpu_throughput = simulations / cpu_time
        gpu_throughput = simulations / gpu_time


        #Prints Results and appends them to the results list
    
        print(f"\nTrial {trial}")
        print(f"CPU Time: {cpu_time:.4f} seconds")
        print(f"GPU Time: {gpu_time:.4f} seconds")
        print(f"Speedup: {speedup:.2f}x")
        print(f"CPU Throughput: {cpu_throughput:,.0f} simulations per second")
        print(f"GPU Throughput: {gpu_throughput:,.0f} simulations per second")
        results.append({"run_id": run_id, "simulations": simulations, "years": years, "trials": trial, "cpu_time_s": cpu_time, "gpu_time_s": gpu_time, "speedup": speedup, "cpu_throughput": cpu_throughput, "gpu_throughput": gpu_throughput})



    #Calculates the arithmetic mean for the performance measurements across all trials
    
    average_cpu_time = sum(row["cpu_time_s"] for row in results) / len(results)
    average_gpu_time = sum(row["gpu_time_s"] for row in results) / len(results)
    average_cpu_throughput = sum(row["cpu_throughput"] for row in results) / len(results)
    average_gpu_throughput = sum(row["gpu_throughput"] for row in results) / len(results)
    average_speedup = sum(row["speedup"] for row in results) /  len(results)


    #Prints averages (arithmetic mean)

    print("\nBenchmark Averages:")
    print(f"Average CPU Time: {average_cpu_time:.4f} seconds")
    print(f"Average GPU Time: {average_gpu_time:.4f} seconds")
    print(f"Average Speedup: {average_speedup:.2f}x")
    print(f"Average CPU Throughput: {average_cpu_throughput:,.0f} simulations per second")
    print(f"Average GPU Throughput: {average_gpu_throughput:,.0f} simulations per second")


    #Locates the path where the results will be stored; creates a path if not found

    output_path = Path(__file__).resolve().parent.parent / "results" / "benchmarks" / "benchmark_results.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)


    #Creates column names and order for the CSV file

    fieldnames = ["run_id", "simulations", "years", "trials", "cpu_time_s", "gpu_time_s", "speedup", "cpu_throughput", "gpu_throughput"]


    #If the file exits, appends the data to CSV format, if it does not exist, it creates the headers and then appends the values

    file_exists = output_path.exists() and output_path.stat().st_size > 0
    with open(output_path, "a",  newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()

        writer.writerows(results)

    print(f"\nBenchmark results saved to {output_path}")


    #Resets the conditions so another benchmark run will wait for user input

    run = "no"
    sim = "no"


    #Finds the location of the script that generates benchmark charts
    
    plot_script = Path(__file__).resolve().parent / "benchmark_plot.py"

    print("\nGenerating research charts...")


    #Executes benchmark_plot.py to generate charts from the benchmark data

    subprocess.run([sys.executable, str(plot_script)], check=True)


    #Allows the user to repeat the simulation, run a different one, or stopping running them

    sim = input("Would you like to run another simulation? (same/different/no) ").lower()
    



   


