import csv
import math

filename = "results/training_data.csv"

data = []

with open(filename, "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        data.append(row)

print("Dataset loaded successfully!")
print("Total recordings:", len(data))
print("\nFirst recording:")

for key, value in data[0].items():
    print(key, ":", value)
    # Select the 16 numerical feature columns
feature_names = [
    key for key in data[0]
    if key not in ["Load_Percentage", "Condition"]
]

# Convert feature values into numbers
features = []

for row in data:
    values = [float(row[name]) for name in feature_names]
    features.append(values)

# Calculate mean and standard deviation
means = []
std_devs = []

for column in range(len(feature_names)):
    values = [row[column] for row in features]

    mean = sum(values) / len(values)

    variance = sum((x - mean) ** 2 for x in values) / len(values)

    std_dev = math.sqrt(variance)

    means.append(mean)
    std_devs.append(std_dev)

# Standardise the data
standardised_data = []

for row in features:
    new_row = []

    for column in range(len(row)):
        if std_devs[column] == 0:
            new_row.append(0)
        else:
            z = (row[column] - means[column]) / std_devs[column]
            new_row.append(z)

    standardised_data.append(new_row)

print("\nFeature standardisation completed!")
print("Number of features:", len(feature_names))
print("First standardised recording:")
print(standardised_data[0])
# Function to calculate Euclidean distance

def calculate_distance(record1, record2):

    distance = 0

    for i in range(len(record1)):
        difference = record1[i] - record2[i]

        distance += difference ** 2

    return math.sqrt(distance)


# Test the distance calculation

distance = calculate_distance(
    standardised_data[0],
    standardised_data[1]
)

print("\nEuclidean Distance Calculation")
print("Distance between first two recordings:", distance)
# Find the 3 nearest neighbours

def find_neighbours(test_index, k=3):

    distances = []

    for i in range(len(standardised_data)):

        # Do not compare a recording with itself
        if i == test_index:
            continue

        distance = calculate_distance(
            standardised_data[test_index],
            standardised_data[i]
        )

        condition = data[i]["Condition"]

        distances.append((distance, condition, i))

    # Sort by distance
    distances.sort(key=lambda x: x[0])

    return distances[:k]


# Test nearest neighbour selection

neighbours = find_neighbours(0, 3)

print("\nThree Nearest Neighbours:")

for distance, condition, index in neighbours:
    print(
        "Recording:", index + 1,
        "| Condition:", condition,
        "| Distance:", round(distance, 4)
    )
# KNN prediction with training-only standardisation

def standardise_training(train_features, test_features):

    means = []
    std_devs = []

    for column in range(len(train_features[0])):

        values = [row[column] for row in train_features]

        mean = sum(values) / len(values)

        variance = sum(
            (x - mean) ** 2 for x in values
        ) / len(values)

        std_dev = math.sqrt(variance)

        means.append(mean)
        std_devs.append(std_dev)

    def transform(row):
        result = []

        for i in range(len(row)):
            if std_devs[i] == 0:
                result.append(0)
            else:
                result.append(
                    (row[i] - means[i]) / std_devs[i]
                )

        return result

    train_scaled = [transform(row) for row in train_features]
    test_scaled = [transform(row) for row in test_features]

    return train_scaled, test_scaled


def predict_knn(train_features, train_labels, test_record, k=3):

    distances = []

    for i in range(len(train_features)):

        distance = calculate_distance(
            test_record,
            train_features[i]
        )

        distances.append((distance, train_labels[i]))

    distances.sort(key=lambda item: item[0])

    nearest = distances[:k]

    healthy_votes = sum(
        1 for distance, label in nearest
        if label == "Healthy"
    )

    broken_votes = sum(
        1 for distance, label in nearest
        if label == "Broken Tooth"
    )

    if healthy_votes > broken_votes:
        return "Healthy"

    return "Broken Tooth"


# Leave-One-Load-Out evaluation

actual = []
predicted = []

for load in range(0, 100, 10):

    train_features = []
    train_labels = []

    test_features = []
    test_labels = []

    for i in range(len(data)):

        if int(data[i]["Load_Percentage"]) == load:

            test_features.append(features[i])
            test_labels.append(data[i]["Condition"])

        else:

            train_features.append(features[i])
            train_labels.append(data[i]["Condition"])

    train_scaled, test_scaled = standardise_training(
        train_features,
        test_features
    )

    print("\nTesting load:", load, "%")

    for i in range(len(test_scaled)):

        prediction = predict_knn(
            train_scaled,
            train_labels,
            test_scaled[i],
            k=3
        )

        actual.append(test_labels[i])
        predicted.append(prediction)

        print("Actual:", test_labels[i])
        print("Predicted:", prediction)


# Calculate accuracy

correct = 0

for i in range(len(actual)):

    if actual[i] == predicted[i]:
        correct += 1

accuracy = (correct / len(actual)) * 100

print("\n========== FINAL RESULTS ==========")
print("Total predictions:", len(actual))
print("Correct predictions:", correct)
print("Incorrect predictions:", len(actual) - correct)
print("Accuracy:", round(accuracy, 2), "%")
# Confusion Matrix

true_healthy = 0
true_broken = 0
false_healthy = 0
false_broken = 0

for i in range(len(actual)):

    if actual[i] == "Healthy" and predicted[i] == "Healthy":
        true_healthy += 1

    elif actual[i] == "Broken Tooth" and predicted[i] == "Broken Tooth":
        true_broken += 1

    elif actual[i] == "Broken Tooth" and predicted[i] == "Healthy":
        false_healthy += 1

    elif actual[i] == "Healthy" and predicted[i] == "Broken Tooth":
        false_broken += 1

print("\nCONFUSION MATRIX")
print("Actual Healthy predicted Healthy:", true_healthy)
print("Actual Healthy predicted Broken:", false_broken)
print("Actual Broken predicted Healthy:", false_healthy)
print("Actual Broken predicted Broken:", true_broken)
print("\nINCORRECT PREDICTIONS")

for i in range(len(actual)):

    if actual[i] != predicted[i]:

        print(
            "Load:", data[i]["Load_Percentage"], "%",
            "| Actual:", actual[i],
            "| Predicted:", predicted[i]
        )