#ifndef NB_GAUSSIAN_H
#define NB_GAUSSIAN_H

#include <vector>
#include <utility>

class LossFunction {
public:
    // Mean Squared Error loss: (1 / (m)) * sum (actual - pred)^2
    double MSE(std::vector<double> pred, std::vector<double> actual);
};


class NBGaussian {

public:
    NBGaussian();

    // Train Function of the Gaussian Naive Bayes model
    void train(std::vector<std::vector<double>> x, std::vector<double> y);

    // Predict Function for the labels for a batch of samples
    std::vector<double> predict(std::vector<std::vector<double>> x);

    // Predict Function helper to predict label for a single sample (used internally by predict)
    double gettingValues(std::vector<double> x);

    // Computing mean and population standard deviation for each feature
    std::pair<std::vector<double>, std::vector<double>>
    getMeanAndStandardDeviation(std::vector<std::vector<double>> x);

    // Gaussian probability density function for one feature
    double Gaussian_Curve(double x, double mean, double std_dev);

private:
    // Number of training samples
    int sz = 0;

    // Number of features per sample
    int features = 0;

    // Unique class labels
    std::vector<double> labels;

    // Count of samples per label (aligned with labels)
    std::vector<int> label_counts;

    // Per-label, per-feature means: [num_labels][features]
    std::vector<std::vector<double>> means;

    // Per-label, per-feature std devs: [num_labels][features]
    std::vector<std::vector<double>> standard_deviations;

    // Total number of data points (for priors)
    int total_datapoints = 0;

    // Number of unique labels
    int num_labels = 0;
};

#endif // NB_GAUSSIAN_H
