/**
 * @file perceptron.c
 * 
 * @author Pedro Santos Pozza
 * 
 * @brief This file implements the classic single-layer perceptron
 *        algorithm for binary classification.
 *
 * @details The implementation is based on Rosenblat's algorithm
 *          presented on "The perceptron: A probabilistic model for 
 *          information storage and organization in the brain""
 *
*/

#include <stdio.h>
#include <stdlib.h>
#include<stdint.h>

#include "perceptron.h"

const uint16_t max_epochs = 1000;
const double ni = 0.1;
const uint8_t n = ATTRIBUTES;

/**
 * @brief This function imports the dataset into Dataset struct
 * 
 * @param[path] String containing the OS path to the dataset
 * 
 * @return Dataset structure separating attributes, class and rows
 */
Dataset read_data(const char *path)
{
    FILE *file = fopen(path, "r");

    if (file == NULL)
    {
        perror("error opening file.\n");
        return (Dataset){NULL, NULL, 0};
    }

    char line[1024];
    uint16_t rows = 0;

    while (fgets(line, sizeof(line), file) != NULL)
    {
        rows++;
    }

    rewind(file);
    
    double param1, param2;
    int y;

    while(fgets(line, sizeof(line), file) != NULL)
    {
        int result = sscanf(line, "%lf, %lf, %d", &param1, &param2, &y);

        if (result == ATTRIBUTES + 1)
        {
            // printf("param1: %lf, param2: %lf, class: %d\n", param1, param2, y);
        }
        else
        {
            printf("incorrect number of parameters\n");
            fclose(file);
            return (Dataset){NULL, NULL, 0};
        }
    }

    rewind(file);

    double (*X)[ATTRIBUTES] = malloc(rows * sizeof(*X));
    int *Y = malloc(rows * sizeof(*Y));

    if (X == NULL || Y == NULL)
    {
        printf("memmory allocation error\n");
        free(X);
        free(Y);
        fclose(file);
        return (Dataset){NULL, NULL, 0};
    }

    uint16_t i = 0;

    while(i < rows && fgets(line, sizeof(line), file) != NULL)
    {
        int result = sscanf(line, "%lf, %lf, %d", &X[i][0], &X[i][1], &Y[i]);

        if (result == ATTRIBUTES + 1)
        {
            i++;
        }
    }

    fclose(file);

    Dataset data;
    data.X = X;
    data.Y = Y;
    data.rows = i;

    return data;
}

/**
 * @brief This function implements perceptron algorithm
 * 
 * @param[data]         Dataset
 * @param[n]            Number of attributes used
 * @param[ni]           Learning rate
 * @param[max_epochs]   Max epochs of training
 * 
 * @return Perceptron struct containing bias and weigths final values
 */
Perceptron algorithm(const char *path, const uint8_t n, const double ni, const uint16_t max_epochs)
{
    /* Initialization */
    double w[n];
    for(int i=0; i<n; i++)
    {
        w[i] = 0;
    }

    double b = 0;
    int e;
    int y_pred;

    Dataset data = read_data(path);

    if (data.X == NULL || data.Y == NULL)
    {
        printf("failed to reach dataset\n");
        return (Perceptron){{0}, 0};
    }

    /* Training */
    for(int it=0; it<max_epochs; it++)
    {
        int errors = 0;
        for(int i=0; i<data.rows; i++)
        {
            double *x = data.X[i];
            int y = data.Y[i];

            double z = b;

            for(int j=0; j<n; j++)
            {
                z = z + w[j] * x[j];
            }

            if(z >= 0)
            {
                y_pred = 1;
            }
            else
            {
                y_pred = 0;
            }

            e = y - y_pred;

            if(e != 0)
            {
                for(int j=0; j<n; j++)
                {
                    w[j] = w[j] + (ni * e * x[j]);
                }

                b = b + (ni * e);
                errors += 1;
            }
        }
        // printf("Epoch: %d | Errors: %d\n", it + 1, errors);
        if(errors == 0)
        {
            break;
        }
    }
    Perceptron perceptron = {0};
    perceptron.bias = b;
    for(int i=0; i<n; i++)
    {
        perceptron.w[i] = w[i];
    }

    free_dataset(data);
    
    return perceptron;
}


/**
 * @brief This function predicts the sample class based on the
 *        trained perceptron
 * 
 * @param[perceptron]   Trained perceptron
 * @param[x]            Pointer to the sample
 * @param[n]            Number of attributes used
 * 
 * @retval Predicted binary class of the sample (0 or 1)
 */
int predict(Perceptron perceptron, Dataset dataset, int row)
{
    double z = perceptron.bias;

    for(int j = 0; j < ATTRIBUTES; j++)
    {
        z += perceptron.w[j] * dataset.X[row][j];
    }

    return (z >= 0) ? 1 : 0;
}


/**
 * @brief This function creates a .csv file with the predicted class
 * 
 * @param[perceptron]   Trained perceptron
 * @param[data]         Test dataset
 * @param[n]            Number of attributes from dataset
 * 
 * @param[path]         OS path to the created .csv
 */
int predict_dataset(Perceptron perceptron, Dataset data, const char *path)
{

    if (data.X == NULL || data.Y == NULL || data.rows == 0)
    {
        printf("Invalid dataset\n");
        return -1;
    }

    FILE *file = fopen(path, "w");

    if(file == NULL)
    {
        printf("couldn't create predict file");
        return -1;
    }

    for(int i=0; i < data.rows; i++)
    {
        int y_pred = predict(perceptron, data, i);

        fprintf(file, "%d\n", y_pred);
    }

    fclose(file);
    
    return 0;
}

void free_dataset(Dataset data)
{
    free(data.X);
    free(data.Y);
}