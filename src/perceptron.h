#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <stdlib.h>
#include <stdint.h>

#define ATTRIBUTES 2

extern const uint16_t max_epochs;
extern const double ni;
extern const uint8_t n;

typedef struct
{
    /* data */
    double (*X)[ATTRIBUTES];
    int *Y;
    uint16_t rows;
}Dataset;

typedef struct
{
    /* perceptron */
    double w[ATTRIBUTES];
    double bias;
}Perceptron;


Dataset read_data(const char *path);
Perceptron algorithm(const char *path, const uint8_t n, const double ni, const uint16_t max_epochs);
int predict(Perceptron perceptron, Dataset dataset, int row);
int predict_dataset(Perceptron perceptron, Dataset data, const char *path);
void free_dataset(Dataset data);

#endif