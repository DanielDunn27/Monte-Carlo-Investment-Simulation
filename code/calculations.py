def calculate_final(initial, rate, years):
    final_value = initial * (1 + rate) ** years
    return final_value

def calculate_profit(initial, final):
    profit = final - initial
    return profit

def calculate_percentage_return(initial, final):
    percentage_return = (final - initial) / initial * 100
    return percentage_return

