
import numpy as np
import pandas as pd  # read csv files
import matplotlib.pyplot as plt  # draw graphs
from pathlib import Path

# read data from csv file
data = pd.read_csv(Path(__file__).with_name("data.csv"), header=None)

# similar to c++ vectors ( store in list )
x1_list = data[0].tolist()  # First column: x1 coordinates
x2_list = data[1].tolist()  # Second column: x2 coordinates
y_list = data[2].tolist()  # Third column: class labels (0 or 1)


### plot the dots
def plot_dots():
    for i in range(len(y_list)):
        if y_list[i] == 0:
            plt.scatter(
                x1_list[i],
                x2_list[i],
                color='red',
                edgecolor='black'
            )
        else:
            plt.scatter(
                x1_list[i],
                x2_list[i],
                color='blue',
                edgecolor='black'
            )

### plot raw data 
def plot_raw_data():
    plt.figure(figsize=(6,5))
    plot_dots()
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("Raw Dataset (data.csv)")
    plt.grid()


### draw a line
def draw_line(weight1, weight2, bias, color='red', style='-', label=None):
    if weight2 == 0:
        if weight1 == 0:
            return

        x = -bias / weight1
        plt.axvline(x=x, color=color, linestyle=style, label=label)

    else:
        x_left = min(x1_list)
        x_right = max(x1_list)

        y_left = -(weight1 * x_left + bias) / weight2
        y_right = -(weight1 * x_right + bias) / weight2

        # connect the two points with a line
        plt.plot(
            [x_left, x_right],
            [y_left, y_right],
            color=color,
            linestyle=style,
            label=label
        )


### Generate random weights and bias
def generate_random_weights_and_bias():
    np.random.seed(42)

    weight1 = np.random.randn()
    weight2 = np.random.randn()
    bias = np.random.randn()

    return weight1, weight2, bias


### heuristic perceptron training

### Train the perceptron model
def train_perceptron(weight1, weight2, bias, learning_rate, epoch):

    # save the starting weights and bias
    weight1_history = [weight1]
    weight2_history = [weight2]
    bias_history = [bias]

    # start training process
    for current_epoch in range(epoch):
        for i in range(len(y_list)):
            x1 = x1_list[i]
            x2 = x2_list[i]
            y_true = y_list[i]

            # Calculate the linear combination
            linear_combination = weight1 * x1 + weight2 * x2 + bias

            if linear_combination >= 0:
                y_pred = 1
            else:
                y_pred = 0

            # Calculate the error
            error = y_true - y_pred

            # Update weights and bias
            weight1 += learning_rate * error * x1
            weight2 += learning_rate * error * x2
            bias += learning_rate * error

        # Save the updated weights and bias after each epochs
        weight1_history.append(weight1)
        weight2_history.append(weight2)
        bias_history.append(bias)

    return weight1_history, weight2_history, bias_history


### Plot the training results
def plot_training_results(
    weight1_history,
    weight2_history,
    bias_history,
    learning_rate,
    model_name
):
    plt.figure(figsize=(6, 5))
    plot_dots()

    # starting line
    draw_line(
        weight1_history[0],
        weight2_history[0],
        bias_history[0],
        color='red',
        style='-',
        label='Starting Line'
    )

    # line during training
    for i in range(1, len(weight1_history) - 1):
        draw_line(
            weight1_history[i],
            weight2_history[i],
            bias_history[i],
            color='green',
            style='--'
        )

    # final line
    draw_line(
        weight1_history[-1],
        weight2_history[-1],
        bias_history[-1],
        color='black',
        style='-',
        label='Final Line'
    )

    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.title("{} - Learning Rate: {}".format(model_name, learning_rate))
    plt.grid(True)
    plt.legend()


### run perceptron training
def run_perceptron_training():
    learning_rates = [0.01, 0.1, 1.0]
    # epoch = 65
    # epochs = [65, 35, 10]
    epochs = [65, 65, 65]

    # use the same starting weights and bias for each experiment
    weight1, weight2, bias = generate_random_weights_and_bias()

    for i in range(len(learning_rates)):
        learning_rate = learning_rates[i]
        epoch = epochs[i]

        weight1_history, weight2_history, bias_history = train_perceptron(
            weight1,
            weight2,
            bias,
            learning_rate,
            epoch
        )

        plot_training_results(
            weight1_history,
            weight2_history,
            bias_history,
            learning_rate,
            "Heuristic Perceptron"
        )


### sigmoid function
def sigmoid(z):
    result = 1 / (1 + np.exp(-z))
    return result


### make a prediction
def predict(x1, x2, weight1, weight2, bias):
    linear_combination = weight1 * x1 + weight2 * x2 + bias
    y_hat = sigmoid(linear_combination)
    return y_hat


### calculate the loss
def calculate_loss(y_true, y_hat):
    small_number = 0.0001  # To avoid log(0)

    loss = -(
        y_true * np.log(y_hat + small_number)
        + (1 - y_true) * np.log(1 - y_hat + small_number)
    )

    return loss


### calculate full gradient descent
def calculate_gradient_descent(weight1, weight2, bias):
    total_gradient_w1 = 0
    total_gradient_w2 = 0
    total_gradient_b = 0
    total_loss = 0

    for i in range(len(y_list)):
        x1 = x1_list[i]
        x2 = x2_list[i]
        y_true = y_list[i]

        y_hat = predict(x1, x2, weight1, weight2, bias)

        # Calculate the loss
        loss = calculate_loss(y_true, y_hat)
        total_loss += loss

        # Calculate the error
        error = y_hat - y_true

        # Accumulate gradients
        total_gradient_w1 += error * x1
        total_gradient_w2 += error * x2
        total_gradient_b += error

    # average gradients
    average_gradient_w1 = total_gradient_w1 / len(y_list)
    average_gradient_w2 = total_gradient_w2 / len(y_list)
    average_gradient_b = total_gradient_b / len(y_list)

    # Calculate gradient magnitude for extra credit
    magnitude = np.sqrt(
        average_gradient_w1 ** 2 # ** -> to the power of 
        + average_gradient_w2 ** 2
        + average_gradient_b ** 2
    )

    average_loss = total_loss / len(y_list)

    return average_loss, magnitude


### train sigmoid model using gradient descent
def train_sigmoid_model(weight1, weight2, bias, learning_rate, epoch):

    # save the starting weights and bias
    weight1_history = [weight1]
    weight2_history = [weight2]
    bias_history = [bias]

    # save loss and gradient values
    loss_history = []
    gradient_history = []

    # start training process
    for current_epoch in range(epoch):

        # go through each data point one at a time
        for i in range(len(y_list)):
            x1 = x1_list[i]
            x2 = x2_list[i]
            y_true = y_list[i]

            # Calculate the linear combination
            linear_combination = weight1 * x1 + weight2 * x2 + bias

            # Make a prediction
            y_hat = sigmoid(linear_combination)

            # Calculate the error
            error = y_true - y_hat

            # Update weights and bias
            weight1 += learning_rate * error * x1
            weight2 += learning_rate * error * x2
            bias += learning_rate * error

        # Save the updated weights and bias after each epoch
        weight1_history.append(weight1)
        weight2_history.append(weight2)
        bias_history.append(bias)

        # Calculate loss and gradient using updated weights
        average_loss, magnitude = calculate_gradient_descent(
            weight1,
            weight2,
            bias
        )

        gradient_history.append(magnitude)

        # Save loss every 10 epochs
        if (current_epoch + 1) % 10 == 0:
            loss_history.append(average_loss)

            print(
                "Epoch {}: Average Loss: {}".format(
                    current_epoch + 1,
                    average_loss
                )
            )

    return (
        weight1_history,
        weight2_history,
        bias_history,
        loss_history,
        gradient_history
    )


### plot the loss
def plot_loss(loss_history, learning_rate):
    # Loss is recorded every 10 epochs
    epochs = range(10, len(loss_history) * 10 + 1, 10)

    plt.figure(figsize=(6, 5))
    plt.plot(epochs, loss_history)

    plt.xlabel("Epochs")
    plt.ylabel("Log Loss")
    plt.title("Sigmoid Model - Learning Rate: {}".format(learning_rate))
    plt.grid(True)


### extra credit: plot weights and bias
def plot_weights_and_bias(
    weight1_history,
    weight2_history,
    bias_history,
    learning_rate
):
    epochs = range(len(weight1_history))

    plt.figure(figsize=(6, 5))
    plt.plot(epochs, weight1_history, label='Weight 1')
    plt.plot(epochs, weight2_history, label='Weight 2')
    plt.plot(epochs, bias_history, label='Bias')

    plt.xlabel("Epochs")
    plt.ylabel("Values")
    plt.title("Weights and Bias - Learning Rate: {}".format(learning_rate))
    plt.grid(True)
    plt.legend()


### extra credit: plot gradient magnitude
def plot_gradient_magnitude(gradient_history, learning_rate):
    epochs = range(1, len(gradient_history) + 1)

    plt.figure(figsize = (6, 5))
    plt.plot(epochs, gradient_history)

    plt.xlabel("Epochs")
    plt.ylabel("Gradient Magnitude")
    plt.title("Gradient Magnitude - Learning Rate: {}".format(learning_rate))
    plt.grid(True)


### run sigmoid experiment
def run_sigmoid_experiment(learning_rate, epoch):
    weight1, weight2, bias = generate_random_weights_and_bias()

    # train sigmoid model
    (
        weight1_history,
        weight2_history,
        bias_history,
        loss_history,
        gradient_history
    ) = train_sigmoid_model(
        weight1,
        weight2,
        bias,
        learning_rate,
        epoch
    )

    # plot the decision boundary
    plot_training_results(
        weight1_history,
        weight2_history,
        bias_history,
        learning_rate,
        "Sigmoid Model"
    )

    # plot the loss
    plot_loss(loss_history, learning_rate)

    # extra credit plots
    plot_weights_and_bias(
        weight1_history,
        weight2_history,
        bias_history,
        learning_rate
    )

    plot_gradient_magnitude(gradient_history, learning_rate)


### run sigmoid training
def run_sigmoid_training():
    learning_rates = [0.01, 0.1, 0.5]
    # epoch = 100
    epochs = [100, 100, 150]

    for i in range(len(learning_rates)):
        learning_rate = learning_rates[i]
        epoch = epochs[i]

        run_sigmoid_experiment(learning_rate, epoch)


### run the program
def main():
    print("RAW DATA")
    plot_raw_data()

    print("PART 1: HEURISTIC PERCEPTRON")
    run_perceptron_training()

    print("\nPART 2: SIGMOID MODEL")
    run_sigmoid_training()

    # show all graphs
    plt.show()


if __name__ == "__main__":
    main()
