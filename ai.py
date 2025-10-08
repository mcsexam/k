import math

dataset = {
    'example1': {'features': [3, 3], 'label': 'Class A'},
    'example2': {'features': [2, 2], 'label': 'Class A'},
    'example3': {'features': [1, 1], 'label': 'Class B'},
    'example4': {'features': [4, 4], 'label': 'Class B'},
}

def euclidean_distance(point1, point2):
    distance = 0
    for i in range(len(point1)):
        distance += (point1[i] - point2[i]) ** 2
    return math.sqrt(distance)

def k_nearest_neighbor(data, query, k):
    distances = []
    for example in data:
        distance = euclidean_distance(data[example]['features'], query)
        distances.append((example, distance))

    distances.sort(key=lambda x: x[1])
    neighbors = distances[:k]

    class_counts = {}
    for neighbor in neighbors:
        label = data[neighbor[0]]['label']
        if label in class_counts:
            class_counts[label] += 1
        else:
            class_counts[label] = 1

    most_common_label = max(class_counts, key=class_counts.get)
    return most_common_label

def main():
    query_point = [2.5, 2.5]
    k_value = 3

    print("K-Nearest Neighbor Classification:")
    result = k_nearest_neighbor(dataset, query_point, k_value)
    print(f"Query point {query_point} is classified as '{result}'")

if __name__ == '__main__':
    main()
