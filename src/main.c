#include <stdio.h>
#include "perceptron.h"

static char train_path[128];
static char test_path[128];
static char history_path[128];
static char result_path[128];

static const uint8_t n_2d = 2;
static const uint8_t n_4d = 4;

Perceptron perceptron_lin;
Perceptron perceptron_non_lin;
Perceptron perceptron_sintetic;
Perceptron perceptron_banknote_4d;

Dataset iris_data;
Dataset banknote_data;
Dataset sintetic_data;
Dataset banknote_4d_data;

int main(void)
{
    for(int i = 1; i <= 10; i++)
    {
        // Iris dataset
        snprintf(train_path, sizeof(train_path),
                 "data/processed/train/iris_train_%d.csv", i);

        snprintf(test_path, sizeof(test_path),
                 "data/processed/test/iris_test_%d.csv", i);

        snprintf(result_path, sizeof(result_path),
                 "results/iris_%d.csv", i);

        snprintf(history_path, sizeof(history_path),
                 "results/history/iris_%d.csv", i);

        perceptron_lin = algorithm(train_path, n_2d, ni,
                                   max_epochs, history_path);

        iris_data = read_data(test_path, n_2d);

        predict_dataset(perceptron_lin, iris_data, result_path);

        free_dataset(iris_data);
        free_perceptron(perceptron_lin);


        // Banknote dataset
        snprintf(train_path, sizeof(train_path),
                 "data/processed/train/banknote_train_%d.csv", i);

        snprintf(test_path, sizeof(test_path),
                 "data/processed/test/banknote_test_%d.csv", i);

        snprintf(result_path, sizeof(result_path),
                 "results/banknote_%d.csv", i);

        snprintf(history_path, sizeof(history_path),
                 "results/history/banknote_%d.csv", i);

        perceptron_non_lin = algorithm(train_path, n_2d, ni,
                                       max_epochs, history_path);

        banknote_data = read_data(test_path, n_2d);

        predict_dataset(perceptron_non_lin, banknote_data, result_path);

        free_dataset(banknote_data);
        free_perceptron(perceptron_non_lin);


        // Sintetic dataset
        snprintf(train_path, sizeof(train_path),
                 "data/processed/train/sintetic_train_%d.csv", i);

        snprintf(test_path, sizeof(test_path),
                 "data/processed/test/sintetic_test_%d.csv", i);

        snprintf(result_path, sizeof(result_path),
                 "results/sintetic_%d.csv", i);

        snprintf(history_path, sizeof(history_path),
                 "results/history/sintetic_%d.csv", i);

        perceptron_sintetic = algorithm(train_path, n_2d, ni,
                                        max_epochs, history_path);

        sintetic_data = read_data(test_path, n_2d);

        predict_dataset(perceptron_sintetic, sintetic_data, result_path);

        free_dataset(sintetic_data);
        free_perceptron(perceptron_sintetic);


        // Banknote multidimensional dataset
        snprintf(train_path, sizeof(train_path),
                 "data/processed/train/banknote_4d_train_%d.csv", i);

        snprintf(test_path, sizeof(test_path),
                 "data/processed/test/banknote_4d_test_%d.csv", i);

        snprintf(result_path, sizeof(result_path),
                 "results/banknote_4d_%d.csv", i);

        snprintf(history_path, sizeof(history_path),
                 "results/history/banknote_4d_%d.csv", i);

        perceptron_banknote_4d = algorithm(train_path, n_4d, ni,
                                          max_epochs, history_path);

        banknote_4d_data = read_data(test_path, n_4d);

        predict_dataset(perceptron_banknote_4d, banknote_4d_data,
                        result_path);

        free_dataset(banknote_4d_data);
        free_perceptron(perceptron_banknote_4d);
    }

    return 0;
}