# Test queries and ground truths for evaluation
# Based on the "Attention Is All You Need" paper

TEST_QUERIES = [
    "What is the main contribution of the Transformer architecture?",
    "How does self-attention work in the Transformer?",
    "What are the advantages of the Transformer over RNN and CNN models?",
    "What is multi-head attention?",
    "How does positional encoding work in the Transformer?",
]

GROUND_TRUTHS = [
    "The Transformer architecture uses stacked self-attention and point-wise fully connected layers for both encoder and decoder, eliminating the need for recurrence and convolutions.",
    "Self-attention computes attention weights by comparing queries with keys and using these weights to aggregate values, allowing the model to attend to different positions in the sequence.",
    "The Transformer offers better parallelization than RNNs, has constant path length between positions, and achieves higher quality results with less training time.",
    "Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions, using multiple attention heads in parallel.",
    "Positional encoding adds information about the position of tokens in the sequence using sine and cosine functions of different frequencies, since the model has no recurrence or convolution.",
]