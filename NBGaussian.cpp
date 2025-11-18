// IMPORTS
#include "NBGaussian.h"
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>
#include <limits>
using namespace std;


// Our Class NBGaussian (Naive Bayes Gaussian)
NBGaussian::NBGaussian(){}

/**
 * Computes the mean and population standard deviation for each feature in a dataset.
 *
 * @param x A 2D vector where each inner vector represents a data point with multiple features.
 * @return A pair of vectors:
 *         - First vector contains the mean values of each feature.
 *         - Second vector contains the population standard deviation values of each feature.
 *
 * Assumes the input dataset is non-empty and all data points have the same number of features.
 * The population standard deviation is calculated by dividing the sum of squared differences by the number of data points.
 */
pair<vector<double>, vector<double>> NBGaussian::getMeanAndStandardDeviation(vector<vector<double>> x){

    // m stores the number of data points (rows in the dataset)
    const int m = static_cast<int>(x.size());

    // n stores the number of features (columns in the dataset)
    const int n = static_cast<int>(x[0].size());    

    
    // Vectors to hold the mean and standard deviation values for each feature
    vector<double> means;
    vector<double> standard_deviations;
    means.reserve(n);
    standard_deviations.reserve(n);

    // Loop over each feature (column) to calculate mean and standard deviation
    for (int i = 0; i < n; i++) {

        double sum = 0.0; // Sum of all values for the current feature

        // Sum up all values for the i-th feature across all data points
        for (int k = 0; k < m; k++) {
            sum += x[k][i];
        }

        // Calculating mean of the i-th feature
        const double ith_mean = sum / static_cast<double>(m);

        double standard_dev_sum = 0.0; // Sum of squared differences from the mean

        // Calculating the sum of squared differences for standard deviation
        for (int k = 0; k < m; k++) {
            double diff = x[k][i] - ith_mean;
            standard_dev_sum += diff * diff;
        }

        // Calculating the population standard deviation by taking the square root of the average squared difference
        double ith_std = 0.0;
        if (m > 0) {
            ith_std = std::sqrt(standard_dev_sum / static_cast<double>(m));
        }

        // Storing the computed mean and standard deviation for this feature
        means.push_back(ith_mean);
        standard_deviations.push_back(ith_std);
    }


    return make_pair(means, standard_deviations);
}

// Used to train the model and get the means and standard deviations
// It uses the function getMeanAndStandardDeviation
void NBGaussian::train(vector<vector<double>> x, vector<double> y){

    sz = static_cast<int>(x.size());
    features = static_cast<int>(x[0].size());

    labels.clear();
    label_counts.clear();
    means.clear();
    standard_deviations.clear();

    vector<vector<vector<double>>> sorted_x;

    for (size_t i = 0; i<y.size(); i++) {

        double label = y[i];

        auto check_presence = find(labels.begin(), labels.end(), label);
        if (check_presence != labels.end()){
            size_t index = static_cast<size_t>(distance(labels.begin(), check_presence));
            sorted_x[index].push_back(x[i]);
            label_counts[index] += 1;
        } else {
            labels.push_back(label);
            sorted_x.push_back(vector<vector<double>>{x[i]});
            label_counts.push_back(1);
        }

    }

    
    num_labels = static_cast<int>(labels.size());

    // Allocating means and std-devs: one vector per label
    means.assign(num_labels, vector<double>(features));
    standard_deviations.assign(num_labels, vector<double>(features));

    // Computing mean/std for each class separately
    for (int i = 0; i < num_labels; ++i) {
        auto result = getMeanAndStandardDeviation(sorted_x[i]);
        means[i] = result.first;
        standard_deviations[i] = result.second;
    }

    total_datapoints = sz;


}

// This is of course used to predict the set of x values
// As mentioned earlier it uses the function gettingValues 
vector<double> NBGaussian::predict(vector<vector<double>> x){

    vector<double> preds;

    for (int i = 0; i<x.size(); i++) {
        double ith_pred = gettingValues(x[i]);
        preds.push_back(ith_pred);
    }

    return preds;

}

double NBGaussian::Gaussian_Curve(double x, double mean, double std_dev) {

    double exponent_part = (x-mean) / (std_dev);
    exponent_part = exponent_part*exponent_part*(-0.5);

    double norm_factor = 1.0/(std_dev*sqrt(2.0*M_PI));

    return norm_factor*exp(exponent_part);

}

// Used to predict a single y value for x
// Used in predict function
double NBGaussian::gettingValues(vector<double> x){

    double pred_value = -std::numeric_limits<double>::infinity();
    
    double pred;

    for (int i=0; i<num_labels; i++) {
        double prior_probab = static_cast<double>(label_counts[i])/static_cast<double>(total_datapoints);
        double pred_prob = log10(prior_probab);

        for (int k = 0; k<features; k++) {
            double kth_mean = means[i][k];
            double kth_std = standard_deviations[i][k];
            double kth_probab = Gaussian_Curve(x[k], kth_mean, kth_std);
            pred_prob += log10(kth_probab);
        }
        if (pred_prob>pred_value) {
            pred = labels[i];
            pred_value=pred_prob;
        }
    }

    return pred;
}
