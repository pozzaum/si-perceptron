/**
 * @file perceptron.c
 *
 * @author Pedro Santos Pozza
 *
 * @brief This file implements the classic single-layer perceptron
 *        algorithm for binary classification.
 *
 * @details Supports datasets with different numbers of attributes.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#include "perceptron.h"

const uint16_t max_epochs = 1000;
const double ni = 0.1;


/**
 * @brief Imports the dataset into a Dataset structure.
 *
 * @param path OS path to the dataset.
 * @param n Number of attributes.
 *
 * @return Dataset containing attributes, classes and dimensions.
 */
Dataset read_data(const char *path, uint8_t n)
{
    Dataset data = {0};

    if(n == 0)
    {
        printf("Invalid number of attributes\n");
        return data;
    }

    FILE *file = fopen(path, "r");

    if(file == NULL)
    {
        perror("Error opening file");
        return data;
    }

    char line[1024];
    uint16_t rows = 0;

    while(fgets(line, sizeof(line), file) != NULL)
    {
        if(rows == UINT16_MAX)
        {
            fclose(file);
            return (Dataset){0};
        }

        rows++;
    }

    rewind(file);

    if(rows == 0)
    {
        fclose(file);
        return data;
    }

    /* Memory allocation */
    data.X = calloc(rows, sizeof(*data.X));
    data.Y = malloc(rows * sizeof(*data.Y));
    data.rows = rows;
    data.cols = n;

    if(data.X == NULL || data.Y == NULL)
    {
        printf("Memory allocation error\n");
        free_dataset(data);
        fclose(file);
        return (Dataset){0};
    }

    /* Allocate each row */
    for(int i = 0; i < rows; i++)
    {
        data.X[i] = malloc(n * sizeof(double));

        if(data.X[i] == NULL)
        {
            printf("Memory allocation error\n");
            free_dataset(data);
            fclose(file);
            return (Dataset){0};
        }
    }

    /* Extract CSV data */
    uint16_t i = 0;

    while(i < rows && fgets(line, sizeof(line), file) != NULL)
    {
        char *token = strtok(line, ",\r\n");
        char *end;

        /* Extract attributes */
        for(int j = 0; j < n; j++)
        {
            if(token == NULL)
            {
                goto invalid_data;
            }

            data.X[i][j] = strtod(token, &end);

            if(end == token || *end != '\0' ||
               !isfinite(data.X[i][j]))
            {
                goto invalid_data;
            }

            token = strtok(NULL, ",\r\n");
        }

        /* Extract expected class */
        if(token == NULL)
        {
            goto invalid_data;
        }

        long y = strtol(token, &end, 10);

        if(end == token || *end != '\0' ||
           (y != 0 && y != 1))
        {
            goto invalid_data;
        }

        data.Y[i] = (int)y;

        if(strtok(NULL, ",\r\n") != NULL)
        {
            goto invalid_data;
        }

        i++;
    }

    if(i != rows || ferror(file))
    {
        goto invalid_data;
    }

    fclose(file);

    return data;

invalid_data:
    printf("Invalid dataset at row %d\n", i + 1);
    free_dataset(data);
    fclose(file);
    return (Dataset){0};
}


/**
 * @brief Implements the perceptron training algorithm.
 *
 * @param path OS path to the training dataset.
 * @param n Number of attributes.
 * @param ni Learning rate.
 * @param max_epochs Maximum number of training epochs.
 *
 * @return Trained perceptron.
 */
Perceptron algorithm(const char *path, const uint8_t n,
                     const double ni, const uint16_t max_epochs,
                     const char *history_path)
{
    Perceptron perceptron = {0};

    Dataset data = read_data(path, n);

    if(data.X == NULL || data.Y == NULL)
    {
        printf("Failed to reach dataset\n");
        return perceptron;
    }

    /* Initialization */
    perceptron.w = calloc(n, sizeof(double));
    perceptron.bias = 0;
    perceptron.n = n;

    if(perceptron.w == NULL)
    {
        free_dataset(data);
        return (Perceptron){0};
    }

    FILE *history = fopen(history_path, "w");

    if(history == NULL)
    {
        perror("Could not create history file");
        free_dataset(data);
        free_perceptron(perceptron);
        return (Perceptron){0};
    }

    fprintf(history, "epoch,errors,error_rate\n");
    /* Training */
    for(int it = 0; it < max_epochs; it++)
    {
        int errors = 0;

        for(int i = 0; i < data.rows; i++)
        {
            double *x = data.X[i];
            int y = data.Y[i];

            double z = perceptron.bias;

            for(int j = 0; j < n; j++)
            {
                z += perceptron.w[j] * x[j];
            }

            int y_pred = (z >= 0) ? 1 : 0;
            int e = y - y_pred;

            if(e != 0)
            {
                for(int j = 0; j < n; j++)
                {
                    perceptron.w[j] += ni * e * x[j];
                }

                perceptron.bias += ni * e;

                errors++;
            }
        }

        fprintf(history, "%d,%d,%lf\n",
        it + 1,
        errors,
        (double)errors / data.rows);

        if(errors == 0)
        {
            break;
        }
    }
    fclose(history);
    free_dataset(data);

    return perceptron;
}


/**
 * @brief Predicts the class of a sample.
 *
 * @param perceptron Trained perceptron.
 * @param dataset Dataset containing the sample.
 * @param row Sample index.
 *
 * @return Predicted class or -1 on error.
 */
int predict(Perceptron perceptron, Dataset dataset, int row)
{
    if(perceptron.w == NULL || dataset.X == NULL ||
       perceptron.n != dataset.cols ||
       row < 0 || row >= dataset.rows)
    {
        printf("Invalid prediction parameters\n");
        return -1;
    }

    double z = perceptron.bias;

    for(int j = 0; j < perceptron.n; j++)
    {
        z += perceptron.w[j] * dataset.X[row][j];
    }

    return (z >= 0) ? 1 : 0;
}


/**
 * @brief Creates a CSV file with the predicted classes.
 *
 * @param perceptron Trained perceptron.
 * @param data Test dataset.
 * @param path OS path to the output CSV.
 *
 * @return 0 on success or -1 on error.
 */
int predict_dataset(Perceptron perceptron, Dataset data,
                    const char *path)
{
    if(data.X == NULL || data.Y == NULL ||
       data.rows == 0 || perceptron.w == NULL ||
       perceptron.n != data.cols)
    {
        printf("Invalid dataset or perceptron\n");
        return -1;
    }

    FILE *file = fopen(path, "w");

    if(file == NULL)
    {
        perror("Could not create prediction file");
        return -1;
    }

    for(int i = 0; i < data.rows; i++)
    {
        int y_pred = predict(perceptron, data, i);

        if(y_pred < 0 || fprintf(file, "%d\n", y_pred) < 0)
        {
            fclose(file);
            return -1;
        }
    }

    return fclose(file) == 0 ? 0 : -1;
}


/**
 * @brief Frees the memory allocated for the dataset.
 *
 * @param data Dataset to free.
 */
void free_dataset(Dataset data)
{
    if(data.X != NULL)
    {
        for(int i = 0; i < data.rows; i++)
        {
            free(data.X[i]);
        }
    }

    free(data.X);
    free(data.Y);
}


/**
 * @brief Frees the memory allocated for the perceptron.
 *
 * @param perceptron Perceptron to free.
 */
void free_perceptron(Perceptron perceptron)
{
    free(perceptron.w);
}