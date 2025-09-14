#pragma once
#include <cstddef>
#include <vector>

// Euclidean norm
float normalize(const std::vector<float>& v);

// Single cosine similarity between two vectors
float cosine_similarity(const std::vector<float>& x, const std::vector<float>& y);

// Batch cosine similarity (one query vs many docs)
std::vector<float> cosine_similarity_batch(const std::vector<float>& query, const std::vector<std::vector<float>>& docs);