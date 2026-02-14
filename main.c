#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define learnRate 0.1
#define trainNb 10000000

float sigmoid(float *x)
{
    return 1 / (1 + exp(-*x));
}

float sigmoidPrime(float *x)
{
    return *x * (1 - *x);
}

float randomWeight()
{
    return (float)rand() / RAND_MAX;
}

float forward(float *input, float *ww1, float *www2, float *val)
{
    int l = 0;
    
    for (int k = 0; k < 3; k++)
        val[k] = 0;

    for (int j = 0; j < 2; j++)
    {
        for (int k = 0; k < 3; k++)
        {
            val[k] += ww1[l] * input[j];
            l++;
        }
    }
    for (int k = 0; k < 3; k++)
    {
        val[k] = sigmoid(&val[k]);
    }
    l = 0;
    float output = 0;
    for (int j = 0; j < 3; j++)
    {
        output += val[j] * www2[l];
        l++;
    }

    return sigmoid(&output);
}

float backward(float *ww1, float *ww2, float *val, float *input, int *res, float *out)
{
    float o_err = *res - *out;
    float o_delta[3];
    int l = 0;
    for (int j = 3; j < 3; j++)
    {
        o_delta[j] = sigmoidPrime(&val[j]) * ww2[l] * o_err;
        l++;
    }
    l = 0;
    for (int j = 0; j < 2; j++)
    {

        for (int k = 0; k < 3; k++)
        {
            ww1[l] += learnRate * input[j] * o_delta[k];
            l++;
        }
    }
    for (int j = 0; j < 3; j++)
    {
        ww2[j] += learnRate * val[j] * o_err;
    }
}

int main()
{
    srand(time(NULL));
    float data[][2] = {{18, 15}, {12, 15}, {21, 18}, {20, 8}, {16, 20}, {17, 9}, {16, 5}};
    for (int i = 0; i < sizeof(data) / sizeof(data[0]); i++)
    {
        data[i][0] = (float)data[i][0] / 21;
        data[i][1] = (float)data[i][1] / 20;
    }

    static int resp[] = {1, 1, 1, 0, 1, 0, 0};
    float w1[6];
    for (int i = 0; i < 6; i++)
    {
        w1[i] = randomWeight();
    }
    float w2[3];
    for (int i = 0; i < 3; i++)
    {
        w2[i] = randomWeight();
    }
    float hidden[3] = {0, 0, 0};
    float hidd_delta[] = {};
    for (int train = 0; train < trainNb; train++)
    {
        for (size_t d = 0; d < sizeof(data) / sizeof(data[0]); d++)
        {
            float output = forward(data[d], w1, w2, hidden);
            backward(w1, w2, hidden, data[d], &resp[d], &output);
            if (train > trainNb - 10)
            {
                printf("IA: %.12f | %d\n", output, resp[d]);
            }
        }
    }
    for (int i = 0; i < 6; i++)
    {
        printf("w1 : %.12f\n", w1[i]);
    }
    puts("-------------------------");
    for (size_t i = 0; i < 3; i++)
    {
        printf("\nw2 : %.12f", w2[i]);
    }
    printf("\n");
    puts("-----------------------------");
    for (int i = 0; i < sizeof(data) / sizeof(data[0]); i++)
    {
        printf("%d : %f | %d\n", i, forward(data[i], w1, w2, hidden), resp[i]);
    }

    return 0;
}