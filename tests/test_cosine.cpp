#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "../src/cosine.h"

int main() {
    // --- Single cosine similarity ---
    {
        std::vector<float> a = {1, 0};
        std::vector<float> b = {1, 0};
        assert(std::fabs(cosine_similarity(a, b) - 1.0f) < 1e-6); // same
    }
    {
        std::vector<float> a = {1, 0};
        std::vector<float> b = {0, 1};
        assert(std::fabs(cosine_similarity(a, b) - 0.0f) < 1e-6); // orthogonal
    }
    {
        std::vector<float> a = {1, 0};
        std::vector<float> b = {-1, 0};
        assert(std::fabs(cosine_similarity(a, b) + 1.0f) < 1e-6); // opposite
    }

    // --- Batch cosine similarity ---
    {
        std::vector<float> query = {1, 0};
        std::vector<std::vector<float>> docs = {
            {1, 0}, {0, 1}, {-1, 0}
        };
        auto scores = cosine_similarity_batch(query, docs);

        assert(std::fabs(scores[0] - 1.0f) < 1e-6);
        assert(std::fabs(scores[1] - 0.0f) < 1e-6);
        assert(std::fabs(scores[2] + 1.0f) < 1e-6);
    }

    // --- Invariants (should throw) ---
    try {
        std::vector<float> a = {1, 2, 3};
        std::vector<float> b = {1, 2}; // mismatched
        cosine_similarity(a, b);
        assert(false); // should not reach
    } catch (const std::exception& e) {
        std::cout << "[Caught] " << e.what() << std::endl;
    }

    try {
        std::vector<float> empty;
        std::vector<std::vector<float>> docs = {{1, 2, 3}};
        cosine_similarity_batch(empty, docs);
        assert(false);
    } catch (const std::exception& e) {
        std::cout << "[Caught] " << e.what() << std::endl;
    }

    try {
        std::vector<float> zero = {0, 0, 0};
        std::vector<std::vector<float>> docs = {{1, 2, 3}};
        cosine_similarity_batch(zero, docs);
        assert(false);
    } catch (const std::exception& e) {
        std::cout << "[Caught] " << e.what() << std::endl;
    }

    std::cout << "All tests passed [OK]" << std::endl;

    return 0;
}
