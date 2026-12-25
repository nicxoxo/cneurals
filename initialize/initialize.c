/*
 *  initialize.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: fall 21 (curs 21-22)
 *  Last modified: fall 24 (curs 24-25)
 *  Author: Blanca Llauradó,
 *  Modified: Christian Germer, Eduardo i Ania (programació de dinit 30-01-25)
 *
 *  Descripció:
 *  Funcions auxiliars per la creació de l'arquitectura de la xarxa neuronal d'acord amb els paràmetres
 *  indicats en l'arxiu de configuració.
 *
 *
 */

#include "initialize.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Files dels buffers d'activacions (vegeu create_layer):
//  fwd_rows: actv i z, prou per a un batch o per a tot el test d'un cop.
//  bwd_rows: dz i dactv, només s'usen a l'entrenament (un batch).
int fwd_rows = 0;
int bwd_rows = 0;

// Paràmetres de tota la xarxa en blocs contigus. Els de cada capa en són
// trossos consecutius (lay[i].out_weights, lay[i].bias...):
//  W_all, dW_all: pesos i gradients de totes les connexions (n_W elements)
//  B_all, dB_all: biaixos i gradients de totes les capes (n_B elements),
//                 capa 0 primer; els n_B_upd primers són els de les capes
//                 0..num_layers-2, els que actualitza update_weights.
float *W_all = NULL, *dW_all = NULL, *B_all = NULL, *dB_all = NULL;
size_t n_W = 0, n_B = 0, n_B_upd = 0;

//-----------INIT------------
int init() {
    if (create_architecture() != SUCCESS_CREATE_ARCHITECTURE) {
        printf("Error in creating architecture...\n");
        return ERR_INIT;
    }

    return SUCCESS_INIT;
}

//-----------DINIT------------
int dinit() {
    for (int i = 0; i < num_layers; i++)
        free_layer(lay[i]);
    free(lay);
    free(W_all);
    free(dW_all);
    free(B_all);
    free(dB_all);
    for (int i = 0; i < num_training_patterns; i++)
        free(desired_outputs[i]);
    free(desired_outputs);
    free(Validation);
    free(num_neurons);
    return SUCCESS_DINIT;
}

//-----------CREATE NEURAL NETWORK ARCHITECTURE------------
int create_architecture() {
    lay = (layer *)malloc(num_layers * sizeof(layer));

    bwd_rows = batch_size;
    fwd_rows = (num_test_patterns > batch_size) ? num_test_patterns : batch_size;

    n_W = n_B = n_B_upd = 0;
    for (int i = 0; i < num_layers; i++) {
        n_B += num_neurons[i];
        if (i < num_layers - 1) {
            n_W += (size_t)num_neurons[i] * num_neurons[i + 1];
            n_B_upd += num_neurons[i];
        }
    }
    W_all = malloc(n_W * sizeof(float));
    dW_all = malloc(n_W * sizeof(float));
    B_all = malloc(n_B * sizeof(float));
    dB_all = malloc(n_B * sizeof(float));

    size_t ow = 0, ob = 0;
    for (int i = 0; i < num_layers; i++) {
        int m = (i < (num_layers - 1)) ? num_neurons[i + 1] : 0;
        lay[i] = create_layer(num_neurons[i], m, fwd_rows, bwd_rows,
                              W_all + ow, dW_all + ow, B_all + ob, dB_all + ob);
        ow += (size_t)num_neurons[i] * m;
        ob += num_neurons[i];
    }

    // Initialize the weights
    if (initialize_weights() != SUCCESS_INIT_WEIGHTS) {
        printf("Error Initilizing weights...\n");
        return ERR_CREATE_ARCHITECTURE;
    }

    return SUCCESS_CREATE_ARCHITECTURE;
}

//-----------INITIALIZE WEIGHTS------------
int initialize_weights() {
    if (lay == NULL) {
        printf("No layers in Neural Network...\n");
        return ERR_INIT_WEIGHTS;
    }

    for (int i = 0; i < num_layers - 1; i++) {
        for (int j = 0; j < num_neurons[i]; j++) {
            for (int k = 0; k < num_neurons[i + 1]; k++) {
                // Initialize Output Weights for each neuron
                lay[i].out_weights[k * num_neurons[i] + j] =
                    random_between_two(-sqrt((float)2 / (float)num_neurons[i]),
                                       sqrt((float)2 / (float)num_neurons[i]));
                lay[i].dw[k * num_neurons[i] + j] = 0.0;
            }

            if (i > 0)
                lay[i].bias[j] = random_between_two(
                    -sqrt((float)2 / (float)num_neurons[i - 1]),
                    sqrt((float)2 / (float)num_neurons[i - 1]));
        }
    }

    for (int j = 0; j < num_neurons[num_layers - 1]; j++)
        lay[num_layers - 1].bias[j] = random_between_two(
            -sqrt((float)2 / (float)num_neurons[num_layers - 2]),
            sqrt((float)2 / (float)num_neurons[num_layers - 2]));

    return SUCCESS_INIT_WEIGHTS;
}