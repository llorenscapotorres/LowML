#include <stdio.h>
#include <stdlib.h>
#include <time.h>

float train[][2] = {
    {0, 0},
    {1, 2},
    {2, 4},
    {3, 6},
    {4, 8},
    {5, 10}
};

#define TRAIN_ROWS (sizeof(train) / sizeof(train[0]))

float rand_float(void) {
    return (float) rand() / (float) RAND_MAX;
}

float compute_cost(float w, float b) {
    float cost = 0.0f;
    for (size_t i = 0; i < TRAIN_ROWS; i++) {
        float x = train[i][0];
        float ypred = x*w + b;
        float err = ypred - train[i][1];
        cost += err*err;
    }
    cost /= TRAIN_ROWS;
    return cost;
}

void gradient_descent(float lr, float params[2]) {

    float w = params[0];
    float b = params[1];

    float sumDw = 0.0f;
    float sumDb = 0.0f;
    for (size_t i = 0; i < TRAIN_ROWS; i++) {
        float x = train[i][0];
        float y = train[i][1];
        float ypred = x*w + b;
        sumDw += x * (y - ypred);
        sumDb += y - ypred;
    }
    float factor = (-2.0f / (float) TRAIN_ROWS);
    float Dw = factor * sumDw;
    float Db = factor * sumDb;

    w -= lr*Dw;
    b -= lr*Db;

    params[0] = w;
    params[1] = b;
}

int main(void) {
    srand(time(NULL));

    float lr = 1e-3;
    int epochs = 50;
    // y = x*w + b
    float w = rand_float();
    float b = rand_float();

    float params[2] = {w, b};

    float bestw = params[0];
    float bestb = params[0];
    int bestIter = 0;
    float bestCost = compute_cost(bestw, bestb);
    printf("Iteration 0 (random) --> Cost: %f\n", bestCost);
    for (int iter = 0; iter < epochs; iter++) {
        gradient_descent(lr, params);
        float cost = compute_cost(params[0], params[1]);
        printf("Iteration %d --> Cost: %f\n", iter + 1, cost);
        if (cost < bestCost) {
            bestCost = cost;
            bestw = params[0];
            bestb = params[1];
            bestIter = iter + 1;
        }
    }

    printf("Best params: w = %f, b = %f\nBest iteration: %d\n", bestw, bestb, bestIter);

    return 0;
}