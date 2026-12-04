#ifndef PERCEPTRON_H
#define PERCEPTRON_H

#include <stdlib.h>
#include <stdint.h>

extern const uint16_t max_epochs;
extern const double ni;

typedef struct
{
    /* Dataset */
    double **X;
    int *Y;
    uint16_t rows;
    uint8_t cols;
} Dataset;

typedef struct
{
    /* Perceptron */
    double *w;
    double bias;
    uint8_t n;
} Perceptron;


Dataset read_data(const char *path, uint8_t n);

Perceptron algorithm(const char *path, const uint8_t n,
                     const double ni, const uint16_t max_epochs,
                     const char *history_path);

int predict(Perceptron perceptron, Dataset dataset, int row);

int predict_dataset(Perceptron perceptron, Dataset data,
                    const char *path);

void free_dataset(Dataset data);

void free_perceptron(Perceptron perceptron);

#endif