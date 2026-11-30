import numpy as np

class NN():

    def __init__(self):
        self.TrainingInputs = np.array([[0,1,0],
                                        [1,0,0],
                                        [0,1,1],
                                        [0,0,0],
                                        [1,1,1]])
        
        self.TrainingOutputs = np.array([[0],
                                         [0],
                                         [1],
                                         [0],
                                         [1]])

        self.weights1 = 2*np.random.random((3,5)) - 1
        self.weights2 = 2*np.random.random((5, 1)) - 1

    def sigmoid(self, x, deriv=False):
        if deriv==True:
            return x*(1-x)
        return 1/(1+np.exp(-x))

    def forwardProp(self, x, y):
        return self.sigmoid(np.dot(x, y))

    def main(self):
        for j in range(60000):
            iL = self.TrainingInputs
            hL = self.forwardProp(iL, self.weights1)
            output = self.forwardProp(hL, self.weights2)

            loss = self.TrainingOutputs - output
            output_delta = loss*self.sigmoid(output, deriv=True)

            if j% 10000 == 0:
                print("loss: " + str(np.mean(np.abs(loss))))

            hL_loss = output_delta.dot(self.weights2.T)
            hL_delta = hL_loss*self.sigmoid(hL, deriv=True)

            self.weights1 += self.TrainingInputs.T.dot(hL_delta)
            self.weights2 += hL.T.dot(output_delta)

    def modelRun(self, modelInput):
        hL = self.forwardProp(modelInput, self.weights1)
        print("Prediction: ", self.forwardProp(hL, self.weights2))

model = NN()

test_input = np.array([[1, 0, 1]])
model.main()
model.modelRun(test_input)