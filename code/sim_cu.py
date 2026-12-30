import cupy as cp

def run_simulation_gpu(rate, sd, years, simulations):
    rng = cp.random.default_rng(27)


    results = rng.standard_normal(size=(simulations, years)) * sd + rate

    return results

def calculate_final_values_gpu(initial, results):

    final_values = initial * cp.prod(1 + results / 100, axis=1)
    
    return final_values

def calculate_total_percent_gain_gpu(initial, profits):

    total_percent_gain = (profits / initial) * 100

    return total_percent_gain

def calculate_profits_gpu(initial, final_values):

    profits = final_values - initial

    return profits

def calculate_average_values_gpu(final_values):

    average_values = cp.mean(final_values)

    return average_values

def calculate_median_values_gpu(final_values):

    median_values = cp.median(final_values)

    return median_values

def calculate_percentile_5_gpu(final_values):

    percentile_5 = cp.percentile(final_values, 5)

    return percentile_5

def calculate_percentile_95_gpu(final_values):

    percentile_95 = cp.percentile(final_values, 95)

    return percentile_95

    