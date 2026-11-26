import time
import cupy as cp
import numpy as np
import sim_cu
import sim_num


initial = float(input("What is your initial investment amount? "))
rate = float(input("What is your annual interest rate? ")) * 0.01
sd = float(input("What is the estimated standard deviation of the returns? "))
years = int(input("How many years are you investing? "))
simulations = int(input("How many simulations do you want to run? "))
type = input("Do you want to run it using the CPU or GPU ").lower()

if type == "cpu":
    start_time = time.perf_counter()

    results = sim_num.run_simulation(sd, years, simulations)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    print(f"CPU execution time: {elapsed_time:.4f} seconds")




elif type == "gpu": 
    cp.cuda.Stream.null.synchronize()
    start_time = time.perf_counter()

    results = sim_cu.run_simulation_gpu(sd, years, simulations)

    cp.cuda.Stream.null.synchronize()
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    print(f"GPU execution time: {elapsed_time:.4f} seconds")
