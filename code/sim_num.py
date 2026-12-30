import numpy as np


def run_simulation(rate, sd, years, simulations): 
    rng = np.random.default_rng(27)

    returns = rng.normal(rate, sd, size=(simulations, years))
    
    return returns

def calculate_final_values(initial, results):

    final_values = initial * np.prod(1 + results / 100, axis=1)

    return final_values 

def calculate_total_percent_gain(initial, profits):

    total_percent_gain = (profits / initial) * 100

    return total_percent_gain

def calculate_profits(initial, final_values):

    profits = final_values - initial

    return profits

def calculate_average_values(final_values):

    average_values = np.mean(final_values)

    return average_values

def calculate_median_values(final_values):

    median_values = np.median(final_values)

    return median_values

def calculate_percentile_5(final_values):

    percentile_5 = np.percentile(final_values, 5)

    return percentile_5

def calculate_percentile_95(final_values):

    percentile_95 = np.percentile(final_values, 95)

    return percentile_95

    