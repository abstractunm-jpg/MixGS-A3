def should_stop_before_iteration(next_iteration, maximum_iteration):
    """Stop only after the configured maximum iteration has been processed."""
    return int(next_iteration) > int(maximum_iteration)
