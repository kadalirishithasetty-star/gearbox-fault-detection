
import os
import re
import math
import csv

# GEARBOX FAULT DETECTION
# FEATURE EXTRACTION AND CSV EXPORT


# STEP 1: READ DATA

def read_data(filename):

    data = []

    with open(filename, "r") as file:

        for line in file:

            values = line.split()

            if len(values) == 4:

                try:
                    row = [float(value) for value in values]
                    data.append(row)

                except ValueError:
                    continue

    return data


# STEP 2: CALCULATE FEATURES

def calculate_features(dataset):

    features = []

    for column in range(4):

        values = [row[column] for row in dataset]

        n = len(values)

        mean = sum(values) / n

        mav = sum(abs(x) for x in values) / n

        rms = math.sqrt(sum(x*x for x in values) / n)

        variance = sum((x - mean)**2 for x in values) / n

        sd = math.sqrt(variance)

        features.append((mean, mav, rms, sd))

    return features


# STEP 3: IDENTIFY DATASET FOLDERS

healthy_folder = "data/Healthy Data"
faulty_folder = "data/BrokenTooth Data"

healthy_files = os.listdir(healthy_folder)
faulty_files = os.listdir(faulty_folder)


# STEP 4: ANALYSE ALL LOAD CONDITIONS

results = []

print("\nGEARBOX VIBRATION FEATURE ANALYSIS")

for load in range(0, 100, 10):

    healthy_data = []
    faulty_data = []

    for filename in healthy_files:

        if re.search(r"h30hz" + str(load) + r"\.txt$", filename):

            healthy_data = read_data(
                os.path.join(healthy_folder, filename)
            )
            break

    for filename in faulty_files:

        if re.search(r"b30hz" + str(load) + r"\.txt$", filename):

            faulty_data = read_data(
                os.path.join(faulty_folder, filename)
            )
            break

    if not healthy_data or not faulty_data:

        print(load, "% - Missing or empty recording")
        continue

    healthy_features = calculate_features(healthy_data)
    faulty_features = calculate_features(faulty_data)

    for sensor in range(4):

        for condition, features in [
            ("Healthy", healthy_features[sensor]),
            ("Broken Tooth", faulty_features[sensor])
        ]:

            mean, mav, rms, sd = features

            results.append([
                load,
                sensor + 1,
                condition,
                mean,
                mav,
                rms,
                sd
            ])


# STEP 5: EXPORT RESULTS TO CSV

os.makedirs("results", exist_ok=True)

output_file = "results/gearbox_features.csv"

with open(output_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Load_Percentage",
        "Sensor",
        "Condition",
        "Mean",
        "MAV",
        "RMS",
        "Standard_Deviation"
    ])

    writer.writerows(results)


# STEP 6: DISPLAY COMPLETION

print("\nTotal feature records:", len(results))

print("\nCSV FILE CREATED SUCCESSFULLY!")

print("Location:", output_file)

print("\nFEATURE EXTRACTION COMPLETED!")
