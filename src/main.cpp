#include <iostream>   // printing
#include <vector>     // dynamic arrays
#include <cmath>      // math (sqrt, pow, etc.)
#include <cstddef>    // size_t type
#include "cosine.h"



// "Demo/Test Harness"

int main() {
    // Test Cosine Similarity
    std::vector<float> x = {1.0f, 2.0f, 3.0f};
    std::vector<float> y = {2.0f, 3.0f, 4.0f};
    
    float sim = cosine_similarity(x, y);
    std::cout << "Cosine similarity: " << sim << std::endl;

    // Test Cosine Batch Similarity 
    std::vector<float> query = {0.1f, 0.2f, 0.3f};
    std::vector<std::vector<float>> docs = {
        {0.1f, 0.2f, 0.3f},   // same 
        {1.0f, 1.0f, 1.0f},   // close to 1
        {0.0f, 0.5f, 0.0f}    // partial overlap
    };
    
    auto scores = cosine_similarity_batch(query, docs);
    std::cout << "Batch scores:" << std::endl;
    for (size_t i = 0; i < scores.size(); i++) {
        std::cout << "Doc " << i << ": " << scores[i] << std::endl;
    }

    return 0;

}