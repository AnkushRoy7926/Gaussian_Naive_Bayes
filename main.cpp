// THIS FILE AND THE DATA HERE IS AI GENERATED TO TEST THE 
// MAIN MODEL PRESENT IN THE NBGaussian.cpp FILE

#include <iostream>
#include <vector>
#include "NBGaussian.h"

int main() {
    // Training data: 2D points
    // Class 0: near (1, 1)
    // Class 1: near (5, 5)
    std::vector<std::vector<double>> X_train = {
        {0.9, 1.1},   // class 0
        {1.2, 0.8},   // class 0
        {1.0, 1.0},   // class 0
        {1.1, 0.9},   // class 0

        {4.8, 5.2},   // class 1
        {5.1, 4.9},   // class 1
        {5.3, 5.0},   // class 1
        {4.9, 5.1}    // class 1
    };

    // Corresponding labels
    std::vector<double> y_train = {
        0, 0, 0, 0,   // first 4 are class 0
        1, 1, 1, 1    // next 4 are class 1
    };

    // Create and train the model
    NBGaussian model;
    model.train(X_train, y_train);

    // Test data
    std::vector<std::vector<double>> X_test = {
        {1.0, 1.2},   // close to class 0 cluster
        {0.8, 0.9},   // close to class 0 cluster
        {5.2, 4.8},   // close to class 1 cluster
        {4.7, 5.3},   // close to class 1 cluster
        {3.0, 3.0}    // roughly in the middle (could go either way)
    };

    // Predict
    std::vector<double> preds = model.predict(X_test);

    // Print predictions
    std::cout << "Test points and predicted labels:\n";
    for (size_t i = 0; i < X_test.size(); ++i) {
        std::cout << "Point " << i << " = ("
                  << X_test[i][0] << ", " << X_test[i][1] << ") -> "
                  << preds[i] << "\n";
    }

    return 0;
}
