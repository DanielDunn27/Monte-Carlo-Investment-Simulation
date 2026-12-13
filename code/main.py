import sim_num

from calculations import calculate_final, calculate_percentage_return, calculate_profit
import matplotlib.pyplot as plt

run = input("Do you want to run the simulation? (yes/no) ").lower()
initial = float(input("What is your initial investment amount? "))
rate = float(input("What is your annual interest rate? ")) * 0.01
sd = float(input("What is the estimated standard deviation of the returns? "))
years = int(input("How many years are you investing? "))
simulations = int(input("How many simulations do you want to run? "))
type = input("Do you want to run it using the CPU or GPU ").lower()
sim = "same"

while run == "yes" or sim == "same" or sim == "different":
    if sim == "different": 
        initial = float(input("What is your initial investment amount? "))
        rate = float(input("What is your annual interest rate? ")) * 0.01
        sd = float(input("What is the estimated standard deviation of the returns? "))
        years = int(input("How many years are you investing? "))
        simulations = int(input("How many simulations do you want to run? "))
        type = input("Do you want to run it using the CPU or GPU ").lower()

    if type == "cpu":
        final_value = calculate_final(initial, rate, years)
        print(f"Your exact final output is ${final_value:,.2f}")

        profit = calculate_profit(initial, final_value)
        print(f"Your exact final profit earned is ${profit:,.2f}")

        percentage_return = calculate_percentage_return(initial, final_value)
        print(f"Your percentage return is {percentage_return:,.4f}%")

        results = sim_num.run_simulation(rate, sd, years, simulations) + rate * 100
        print("The shape of the simulations is ", results.shape)
        #print("The percentage gain/loss for each year of each simulation is ", results)

        final_values = sim_num.calculate_final_values (initial, results)
        #print("The final value for each simulation is ", final_values)

        profits = sim_num.calculate_profits(initial, final_values)
        #print("The profits for each simulation is ", profits)

        total_percent_gain = sim_num.calculate_total_percent_gain(initial, profits)
        #print(f"The total percent profit for each simulation is {total_percent_gain}%")

        average_values = sim_num.calculate_average_values(final_values)
        print(f"The average final value is ${average_values:,.4f}")

        median_values = sim_num.calculate_median_values(final_values)
        print(f"The median final value is ${median_values:,.4f}")

        percentile_5 = sim_num.calculate_percentile_5(final_values)
        print(f"The 5th percentile final value is ${percentile_5:,.4f}")

        percentile_95 = sim_num.calculate_percentile_95(final_values)
        print(f"The 95th percentile final value is ${percentile_95:,.4f}")

        plt.hist(final_values, color="black", edgecolor="gray", bins=50)
        plt.axvline(average_values, color="blue", label="Mean", linestyle="--", linewidth = 2)
        plt.axvline(median_values, color="orange", label="Median", linestyle="-.", linewidth=2)
        plt.axvline (percentile_5, color="red", linestyle=":", linewidth=2, label=f"5th Percentile: ${percentile_5:,.0f}")
        plt.axvline (percentile_95, color="green", linestyle=":", linewidth=2, label=f"95th Percentile: ${percentile_95:,.0f}")
        plt.title("Monte Carlo Investments Simulation")
        plt.xlabel("Final Investment Value in Dollars")
        plt.ylabel("Number of Simulations")
        plt.legend()
        plt.show()

    elif type == "gpu":
        import cupy as cp
        import sim_cu
        final_value = calculate_final(initial, rate, years)
        print(f"Your exact final output is ${final_value:,.2f}")
        
        profit = calculate_profit(initial, final_value)
        print(f"Your exact final profit earned is ${profit:,.2f}")
        
        percentage_return = calculate_percentage_return(initial, final_value)
        print(f"Your percentage return is {percentage_return:,.4f}%")
        
        results = sim_cu.run_simulation_gpu(rate, sd, years, simulations) + rate * 100
        print("The shape of the simulations is ", results.shape)
        #print("The percentage gain/loss for each year of each simulation is ", results)
        
        final_values_gpu = sim_cu.calculate_final_values_gpu (initial, results)
        final_values_cpu = cp.asnumpy(final_values_gpu)
        #print("The final value for each simulation is ", final_values)
        
        profits_gpu = sim_cu.calculate_profits_gpu(initial, final_values_gpu)
        #profits_cpu = cp.asnumpy(profits_gpu)
        #print("The profits for each simulation is ", profits)
        
        total_percent_gain_gpu = sim_cu.calculate_total_percent_gain_gpu(initial, profits_gpu)
        #total_percent_gain_cpu = cp.asnumpy(total_percent_gain_gpu)
        #print(f"The total percent profit for each simulation is {total_percent_gain}%")
        
        average_values_gpu = sim_cu.calculate_average_values_gpu(final_values_gpu)
        average_values_cpu = average_values_gpu.item()
        print(f"The average final value is ${average_values_cpu:,.4f}")
        
        median_values_gpu = sim_cu.calculate_median_values_gpu(final_values_gpu)
        median_values_cpu = median_values_gpu.item()

        print(f"The median final value is ${median_values_cpu:,.4f}")
        
        percentile_5_gpu = sim_cu.calculate_percentile_5_gpu(final_values_gpu)
        percentile_5_cpu = percentile_5_gpu.item()

        print(f"The 5th percentile final value is ${percentile_5_cpu:,.4f}")
        
        percentile_95_gpu = sim_cu.calculate_percentile_95_gpu(final_values_gpu)
        percentile_95_cpu = percentile_95_gpu.item()
        print(f"The 95th percentile final value is ${percentile_95_cpu:,.4f}")

        plt.hist(final_values_cpu, color="black", edgecolor="gray", bins=50)
        plt.axvline(average_values_cpu, color="blue", label="Mean", linestyle="--", linewidth = 2)
        plt.axvline(median_values_cpu, color="orange", label="Median", linestyle="-.", linewidth=2)
        plt.axvline (percentile_5_cpu, color="red", linestyle=":", linewidth=2, label=f"5th Percentile: ${percentile_5_gpu:,.0f}")
        plt.axvline (percentile_95_cpu, color="green", linestyle=":", linewidth=2, label=f"95th Percentile: ${percentile_95_gpu:,.0f}")
        plt.title("Monte Carlo Investments Simulation")
        plt.xlabel("Final Investment Value in Dollars")
        plt.ylabel("Number of Simulations")
        plt.legend()
        plt.show()
    run = False
    sim = input("Do you want to run the same simulation, a different simulation, or no simulation? (same/different/no) ").lower()


