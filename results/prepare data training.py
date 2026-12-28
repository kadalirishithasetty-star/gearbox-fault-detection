import csv

input_file = "results/gearbox_features.csv"
output_file = "results/training_data.csv"

recordings = {}

with open(input_file, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        key = (row["Load_Percentage"], row["Condition"])

        if key not in recordings:
            recordings[key] = {}

        sensor = row["Sensor"]

        recordings[key][sensor] = [
            row["Mean"],
            row["MAV"],
            row["RMS"],
            row["Standard_Deviation"]
        ]

headers = ["Load_Percentage", "Condition"]

for sensor in range(1, 5):
    for feature in ["Mean", "MAV", "RMS", "Standard_Deviation"]:
        headers.append(f"Sensor{sensor}_{feature}")

with open(output_file, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(headers)

    for (load, condition), sensors in recordings.items():
        output_row = [load, condition]

        for sensor in range(1, 5):
            output_row.extend(sensors[str(sensor)])

        writer.writerow(output_row)

print("Training dataset created!")
print("Number of recordings:", len(recordings))
print("Number of features per recording: 16")