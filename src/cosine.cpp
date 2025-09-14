#include "cosine.h"
#include <cmath> 
#include <stdexcept> //error handling
#include <vector>

float normalize(const std::vector<float>& v) {
    float accumulator = 0.0f;
    //Norm = sqrt(v1^2 + v2^2 + v3^2...)
    for (size_t i = 0; i < v.size(); i++){
        accumulator += v[i] * v[i]; //sum of squares
    }
    return std::sqrt(accumulator);
}   


//Single Cosine Similarity 

    //Start 2 vectors
        //Dot Product
            //if vectors point in same direction, dot is large positive (+). 

            //if vectors are orthogonal, dot is 0.

            //if vectors point in opposite direction, dot is negative (-).
        //Norm
            //Euclidean length of a line

            //Makes it so direction matters not magnitude

float cosine_similarity(const std::vector<float>& x, const std::vector<float>& y) {
    // needs to be same length
    if(x.size() != y.size()){
        throw std::runtime_error("Vectors must be same length");
    }

    float accumulator = 0.0;

    //Dot Product = (x1)(y1) + (x2)(y2) + (x3)(y3)...
    for (size_t i = 0; i < x.size(); i++){
        accumulator += x[i] * y[i]; 
    }
    
    float norm_x = normalize(x);
    float norm_y = normalize(y);

    return accumulator / (norm_x * norm_y);
}


//Batch Cosine Similarity

    //Take N vectors
        //Dot Products
            //High (+): same direction
            //0: orthogonal
            //Negative (-): opposite direction

        //Norms
            //Precompute once per vector
            //Reuse for all comparisons

    //Result
        //N x N similarity matrix
        //Diagonal = 1 (self-similarity)

std::vector<float> cosine_similarity_batch(const std::vector<float>& query, const std::vector<std::vector<float>>& docs){
    // Query must exist and be valid
    if (query.empty()) {
        throw std::runtime_error("Query is empty");
    }
    if (normalize(query) == 0) {
        throw std::runtime_error("Query has zero norm");
    }

    std::vector<float> batch;
    batch.reserve(docs.size()); // pre-allocate for speed
    for (size_t i = 0; i < docs.size(); i++){
        // Each doc must match query dimension
        if (query.size() != docs[i].size()) {
            throw std::runtime_error("Doc dimension mismatch");
        }
        batch.push_back(cosine_similarity(query, docs[i]));
    }
    return batch;
}    