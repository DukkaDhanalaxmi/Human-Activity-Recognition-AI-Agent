import pandas as pd


def activity_summary(results):

    counts = results["activity"].value_counts()

    return counts


def dominant_activity(results):

    return results["activity"].mode()[0]