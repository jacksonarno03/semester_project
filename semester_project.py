import random
import math

#CLEAN AND READ DATA#
def read_data():
    devices = []
    with open("sensor_device_logs.csv", "r") as file:
        header = file.readline()
        #Read#
        for line in file:
            #Parse#
            data = line.strip().split(",")
            device_id = data[0].strip()
            status = data[1].strip()
            temperature = data[2].strip()
            battery = data[3].strip()
            site = data[4].strip()
            #Clean#
            status = status.strip()
            site = site.strip()
            if temperature == "":
                temperature = 0 #set empty temps to 0 so program can still run#
            else:
                temperature = float(temperature)
            battery = int(battery)
            #Store#
            device = {
                "device_id": device_id,
                "status": status,
                "temperature": temperature,
                "battery": battery,
                "site": site
            }
            devices.append(device)
    return devices

devices = read_data()

#SORT DATA#
def sort_temp(data):
    sorted_data = sorted(data, key=lambda x: x["temperature"], reverse=True)
    return sorted_data

def find_error(data):
    errors = []
    for device in data:
        if device["status"] == "ERROR":
            errors.append(device)
    return errors

def avg_site(data):
    site_data = {}
    for device in data:
        site = device["site"]
        temperature = device["temperature"]
        battery = device["battery"]
        if site not in site_data:
            site_data[site] = {
                "temperatures": [],
                "batteries": []
            }
        site_data[site]["temperatures"].append(temperature)
        site_data[site]["batteries"].append(battery)

    print()
    print("Average Information by Site")
    for site in site_data:
        temperatures = site_data[site]["temperatures"]
        batteries = site_data[site]["batteries"]
        average_temperature = sum(temperatures) / len(temperatures)
        average_battery = sum(batteries) / len(batteries)
        print(site)
        print("Average temperature:", round(average_temperature, 2))
        print("Average battery:", round(average_battery, 2))
        print()

sorted_devices = sort_temp(devices)

print()
print("Devices Sorted by Temperature")
for device in sorted_devices:
    print(device["device_id"], device["temperature"])

errors = find_error(devices)

print()
print("Devices With Errors")
for device in errors:
    print(device)

avg_site(devices)

def linear_search_by_input(data):
    value = input("What device ID do you want me to find? ")
    for i in range(len(data)):
        if data[i]["device_id"] == value:
            return i
    return -1

print("Found at index", linear_search_by_input(devices))

def sort_by_input(data):
    value_sort = input("What would you like me to sort by? ").lower()
    sorted_data = sorted(data, key=lambda x: x[value_sort])
    return sorted_data, value_sort
sorted_devices, value_sort = sort_by_input(devices)
for device in sorted_devices:
    print(device)

def binary_search_using_sorted_set(data, sort_by_input):
    target = input("What would you like to find in your sorted set? ")
    low = 0
    high = len(data) -1
    while low <= high:
        mid = (low + high) // 2
        if str(data[mid][sort_by_input]) == target:
            return mid
        elif str(data[mid][sort_by_input]) < target:
            low = mid + 1
        else:
            high = mid - 1
    return -1

print("Found at index", binary_search_using_sorted_set(sorted_devices, value_sort))
print()

def prep_data(data, sites):

    X = []
    y = []

    for device in data:

        inputs = [
            device["temperature"] / 50,
            device["battery"] / 100
        ]

        for site in sites:
            if device["site"] == site:
                inputs.append(1)
            else:
                inputs.append(0)

        X.append(inputs)

        if device["status"] == "OK":
            y.append([1, 0, 0])

        elif device["status"] == "WARN":
            y.append([0, 1, 0])

        elif device["status"] == "ERROR":
            y.append([0, 0, 1])

    return X, y


def neural_network(input_size, hidden_size=5, output_size=3):

    network = {
        "weights_input_hidden": [],
        "bias_hidden": [],
        "weights_hidden_output": [],
        "bias_output": []
    }


    for i in range(input_size):
        weights = []

        for j in range(hidden_size):
            weights.append(random.uniform(-1, 1))

        network["weights_input_hidden"].append(weights)


    for i in range(hidden_size):
        network["bias_hidden"].append(random.uniform(-1, 1))


    for i in range(hidden_size):
        weights = []

        for j in range(output_size):
            weights.append(random.uniform(-1, 1))

        network["weights_hidden_output"].append(weights)


    for i in range(output_size):
        network["bias_output"].append(random.uniform(-1, 1))

    return network

def sigmoid(value):
    return 1/(1 + math.exp(-value))

def sigmoid_derivative(value):
    return value * (1 - value)

def softmax(values):

    exp_values = []

    largest = max(values)

    for value in values:

        exp_values.append(math.exp(value - largest))

    total = sum(exp_values)

    probabilities = []

    for value in exp_values:
        probabilities.append(value / total)

    return probabilities

def forward(network, inputs):

    hidden_size = len(network["bias_hidden"])
    output_size = len(network["bias_output"])
    hidden_outputs = []
    
    for j in range(hidden_size):
        total = network["bias_hidden"][j]
        for i in range(len(inputs)):
            total += (inputs[i] * network["weights_input_hidden"][i][j])
            
        hidden_outputs.append(sigmoid(total))

    output_values = []

    for j in range(output_size):
        total = network["bias_output"][j]
        for i in range(hidden_size):
            total += (hidden_outputs[i] * network["weights_hidden_output"][i][j])

        output_values.append(total)
    predictions = softmax(output_values)

    return hidden_outputs, predictions


def training_code(network, X, y, epochs=5000, learning_rate=0.1):
    hidden_size = len(network["bias_hidden"])
    output_size = len(network["bias_output"])
    training_data = list(zip(X, y))
    for epoch in range(epochs):
        total_error = 0
        
        random.shuffle(training_data)
        for inputs, expected in training_data:
            hidden_outputs, predictions = forward(network, inputs)
            
            output_errors = []

            for i in range(output_size):
                error = predictions[i] - expected[i]
                output_errors.append(error)
                total_error += error ** 2

            hidden_errors = []

            for i in range(hidden_size):
                error = 0
                for j in range(output_size):
                    error += (output_errors[j] * network["weights_hidden_output"][i][j])

                error*= sigmoid_derivative(hidden_outputs[i])
                hidden_errors.append(error)

            for i in range(hidden_size):
                 for j in range(output_size):
                     network["weights_hidden_output"][i][j] -= (learning_rate * output_errors[j] *hidden_outputs[i])

            for i in range(output_size):
                network["bias_output"][i] -= (learning_rate * output_errors[i])

            for i in range(len(inputs)):
                for j in range(hidden_size):
                    network["weights_input_hidden"][i][j] -= (learning_rate * hidden_errors[j] * inputs[i])

            for i in range(hidden_size):
                network["bias_hidden"][i] -= (learning_rate * hidden_errors[i])

            pass

        if epoch % 500 == 0:
            print(
                "Epoch:", epoch,
                "Error:", round(total_error / len(X), 5)
            )
    return network

    
def make_prediction(network):
    temperature = float(input("Enter Temperature: "))
    battery = float(input("Enter Battery Level: "))
    site = input("Enter Site: ").strip()

    inputs = [
        temperature / 50,
        battery / 100
    ]

    for known_site in network["sites"]:
        if site == known_site:
            inputs.append(1)
        else:
            inputs.append(0)

    hidden_outputs, predictions = forward(network, inputs)

    statuses = ["OK", "WARN", "ERROR"]

    print()
    print("Prediction probabilities:")

    for i in range(3):
        print(
            statuses[i],
            round(predictions[i] * 100, 2),
            "%"
        )


sites = sorted(set(device["site"] for device in devices))

X, y = prep_data(devices, sites)

network = neural_network(len(X[0]), hidden_size=20, output_size=3)

network["sites"] = sites

network = training_code(network, X, y, epochs=5000, learning_rate=0.1)

print()
print("Training Complete")

make_prediction(network)
