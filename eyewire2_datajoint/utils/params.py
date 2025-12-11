def get_bounds(ew):
    ew = int(ew)
    if ew == 2:
        bounds = (0, 1200, 0, 1200)
    elif ew == 1:
        bounds = (0, 300, 0, 350)
    else:
        raise ValueError("ew must be either 1 or 2")
    return bounds