#include <stdio.h>
#include "perceptron.h"

int main(void)
{

    const char* iris_dataset = "data/processed/train/iris_train_2.csv";
    const char* banknote_dataset = "data/processed/train/banknote_train_2.csv";

    Perceptron perceptron_lin = algorithm(iris_dataset, n, ni, max_epochs);
    printf("perceptron bias [linear dataset]: %lf\n", perceptron_lin.bias);
    for(int i=0; i<n; i++)
    {
        printf("perceptron weights: %lf\n", perceptron_lin.w[i]);
    }

    Perceptron perceptron_non_lin = algorithm(banknote_dataset, n, ni, max_epochs);
    printf("perceptron bias [non linear dataset]: %lf\n", perceptron_non_lin.bias);
    for(int i=0; i<n; i++)
    {
        printf("perceptron weights: %lf\n", perceptron_non_lin.w[i]);
    }

    const char* iris_test = "data/processed/test/iris_test_2.csv";
    const char* banknote_test= "data/processed/test/banknote_test_2.csv";
    Dataset iris_data = read_data(iris_test);
    Dataset banknote_data = read_data(banknote_test);

    predict_dataset(perceptron_lin, iris_data, "results/iris_2.csv");
    predict_dataset(perceptron_non_lin, banknote_data, "results/banknote_2.csv");

    free_dataset(iris_data);
    free_dataset(banknote_data);

    return 0;
}