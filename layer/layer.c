/*
 *  layer.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: fall 21 (curs 21-22)
 *  Last modified: fall 24 (curs 24-25)
 *  Author: Blanca Llauradó,
 *  Modified: Christian Germer
 * 			  Eduardo i Ania (Afegir funció per alliberar la memòria ocupada per la capa. 28-01-25)
 *
 *  Descripció:
 *  Implementació de les funcions auxiliars per la creació de cada capa (layer) de la xarxa neuronal.
 *
 */

#include "layer.h"

#include <stdio.h>
#include <stdlib.h>

/**
 * Versió per batch: actv i z guarden una fila per patró ([rows_fwd x n],
 * índex [b*n + j]); dz i dactv, una fila per patró del batch
 * ([rows_bwd x n]).
 *
 * Pesos, biaixos i gradients (w, dw, bias, dbias) no es reserven aquí: són
 * trossos de blocs contigus de tota la xarxa (vegeu create_architecture),
 * perquè update_weights els pugui recórrer tots en un sol bucle.
 */
layer create_layer(int number_of_neurons, int number_of_neurons_next_layer,
                   int rows_fwd, int rows_bwd,
                   float* w, float* dw, float* bias, float* dbias) {
    layer lay;
    lay.num_neu = number_of_neurons;

    lay.actv = malloc((size_t)rows_fwd * number_of_neurons * sizeof(float));
    lay.z = malloc((size_t)rows_fwd * number_of_neurons * sizeof(float));
    lay.dactv = malloc((size_t)rows_bwd * number_of_neurons * sizeof(float));
    lay.dz = malloc((size_t)rows_bwd * number_of_neurons * sizeof(float));

    lay.bias = bias;
    lay.dbias = dbias;
    lay.out_weights = (number_of_neurons_next_layer > 0) ? w : NULL;
    lay.dw = (number_of_neurons_next_layer > 0) ? dw : NULL;

    return lay;
}

// Allibera els buffers propis de la capa (els blocs de paràmetres els
// allibera dinit)
void free_layer(layer lay) {
    free(lay.actv);
    free(lay.z);
    free(lay.dactv);
    free(lay.dz);
}
