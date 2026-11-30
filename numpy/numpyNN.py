import numpy as np

def sigmoid(x, deriv=False):
    if deriv==True:
        return x*(1-x)
    return 1/(1+ np.exp(-x))

def forward(x, y):
    return sigmoid(np.dot(x, y))

training_input = np.array([[0,1,0],
                           [1,0,0],
                           [0,1,1],
                           [0,0,0],
                           [1,1,1]
])

training_output = np.array([[0],
                            [0],
                            [1],
                            [0],
                            [1]
])

np.random.seed(1)

weights1 = 2*np.random.random((3,5)) -1
weights2 = 2*np.random.random((5,1)) - 1

for j in range(60000):
    nn1 = training_input
    nn2 = forward(nn1, weights1)
    output = forward(nn2,weights2)
    
    # nn2 = sigmoid(np.dot(nn1, weights1))
    # output = sigmoid(np.dot(nn2, weights2))

    loss = training_output - output
    output_delta = loss*sigmoid(output, deriv=True)

    if (j% 10000) == 0:
        print("loss: " + str(np.mean(np.abs(loss))))

    nn2_loss = output_delta.dot(weights2.T)
    nn2_delta = nn2_loss*sigmoid(nn2, deriv=True)

    weights1 += training_input.T.dot(nn2_delta)
    weights2 += nn2.T.dot(output_delta)
    


model_Input = np.array([[1, 0, 1]])

hl = forward(model_Input, weights1)
output = forward(hl, weights2)

print(f"Prediction : {output}")
