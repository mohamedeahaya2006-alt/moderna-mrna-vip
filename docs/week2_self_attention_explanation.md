# Week 2 — Self-Attention Explanation

Self-attention allows every position in a sequence to compare itself with every other position. In this educational implementation, each nucleotide in an mRNA sequence is first converted to a random eight-dimensional embedding. The **Query** projection represents what a position is looking for, the **Key** projection represents what a position offers for matching, and the **Value** projection represents information that the position may contribute to the result.

The mechanism computes dot products between Queries and Keys, producing a square relevance matrix whose size equals the sequence length. It divides these scores by the square root of the Query/Key dimension, `d_k`, before applying softmax. Dividing by `sqrt(d_k)` reduces excessive score magnitude and keeps the probability distribution from becoming too concentrated.

Softmax converts each row of scaled scores into non-negative weights that sum to one. Each output position is a weighted sum of all Value vectors, allowing every position to incorporate information from the sequence. The resulting heatmap uses rows as “attending FROM” positions and columns as “attending TO” positions. A brighter cell means that the row position assigned greater weight to the column position.

Higher weights arise from the random dot-product geometry of this demonstration. **The embedding vectors and projection weights are initialized randomly and are not trained on nucleotide data.** Therefore, this engine does not learn biological relationships or discover meaningful genetic interactions. It demonstrates only the mathematical flow of Transformer-style scaled dot-product self-attention.
