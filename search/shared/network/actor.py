from torch import nn

from .layers import EmbeddingNet, MultiHeadDecoder, MultiHeadEncoder


class DualSequential(nn.Sequential):
    def forward(self, *inputs):
        for module in self._modules.values():
            if type(inputs) == tuple:
                inputs = module(*inputs)
            else:
                inputs = module(inputs)
        return inputs


class Actor(nn.Module):
    def __init__(
        self,
        problem_name,
        embedding_dim,
        hidden_dim,
        n_heads_actor,
        n_heads_decoder,
        n_layers,
        normalization,
        v_range,
        seq_length,
    ):
        super(Actor, self).__init__()

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.n_heads_actor = n_heads_actor
        self.n_heads_decoder = n_heads_decoder
        self.n_layers = n_layers
        self.normalization = normalization
        self.range = v_range
        self.seq_length = seq_length

        if problem_name != "tsp":
            raise ValueError("Only TSP100 is supported")
        self.node_dim = 2

        self.embedder = EmbeddingNet(self.node_dim, self.embedding_dim, self.seq_length)

        self.encoder = DualSequential(
            *(
                MultiHeadEncoder(
                    self.n_heads_actor,
                    self.embedding_dim,
                    self.hidden_dim,
                    self.normalization,
                )
                for _ in range(self.n_layers)
            )
        )  # stack L layers

        self.decoder = MultiHeadDecoder(
            n_heads=self.n_heads_decoder,
            input_dim=self.embedding_dim,
            embed_dim=self.embedding_dim,
        )
