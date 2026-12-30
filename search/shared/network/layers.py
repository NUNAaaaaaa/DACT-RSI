"""DACT 的双视角注意力与位置编码，保留原模型参数名。"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class SkipConnection(nn.Module):
    def __init__(self, module):
        super(SkipConnection, self).__init__()
        self.module = module

    def forward(self, input):
        return input + self.module(input)


class MLP(torch.nn.Module):
    def __init__(
        self, input_dim=128, feed_forward_dim=64, embedding_dim=64, output_dim=1
    ):
        super(MLP, self).__init__()
        self.fc1 = torch.nn.Linear(input_dim, feed_forward_dim)
        self.fc2 = torch.nn.Linear(feed_forward_dim, embedding_dim)
        self.fc3 = torch.nn.Linear(embedding_dim, output_dim)
        self.dropout = torch.nn.Dropout(p=0.05)
        self.ReLU = nn.ReLU(inplace=True)

        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, in_):
        result = self.ReLU(self.fc1(in_))
        result = self.dropout(result)
        result = self.ReLU(self.fc2(result))
        result = self.fc3(result).squeeze(-1)
        return result


class Normalization(nn.Module):
    def __init__(self, embed_dim, normalization="batch"):
        super(Normalization, self).__init__()

        normalizer_class = {"batch": nn.BatchNorm1d, "instance": nn.InstanceNorm1d}.get(
            normalization, None
        )

        self.normalization = normalization

        if not self.normalization == "layer":
            self.normalizer = normalizer_class(embed_dim, affine=True)

    def init_parameters(self):

        for name, param in self.named_parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, input):
        if self.normalization == "layer":
            return (input - input.mean((1, 2)).view(-1, 1, 1)) / torch.sqrt(
                input.var((1, 2)).view(-1, 1, 1) + 1e-05
            )

        if isinstance(self.normalizer, nn.BatchNorm1d):
            return self.normalizer(input.view(-1, input.size(-1))).view(*input.size())
        elif isinstance(self.normalizer, nn.InstanceNorm1d):
            return self.normalizer(input.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            assert self.normalizer is None, "Unknown normalizer type"
            return input


class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads, input_dim, embed_dim=None, val_dim=None, key_dim=None):
        super(MultiHeadAttention, self).__init__()

        self.n_heads = n_heads

        self.key_dim = self.val_dim = embed_dim // n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.norm_factor = 1 / math.sqrt(1 * self.key_dim)

        self.W_query_node = nn.Parameter(
            torch.Tensor(n_heads, self.input_dim, self.key_dim)
        )
        self.W_query_pos = nn.Parameter(
            torch.Tensor(n_heads, self.input_dim, self.key_dim)
        )
        self.W_key_node = nn.Parameter(
            torch.Tensor(n_heads, self.input_dim, self.key_dim)
        )
        self.W_key_pos = nn.Parameter(
            torch.Tensor(n_heads, self.input_dim, self.key_dim)
        )

        self.W_val_node = nn.Parameter(
            torch.Tensor(2 * n_heads, self.input_dim, self.val_dim)
        )
        self.W_val_pos = nn.Parameter(
            torch.Tensor(2 * n_heads, self.input_dim, self.val_dim)
        )

        if embed_dim is not None:
            self.W_out_node = nn.Parameter(
                torch.Tensor(n_heads, 2 * self.key_dim, embed_dim)
            )
            self.W_out_pos = nn.Parameter(
                torch.Tensor(n_heads, 2 * self.key_dim, embed_dim)
            )

        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, h_node_in, h_pos_in):  # input (NFEs, PFEs)

        batch_size, graph_size, input_dim = h_node_in.size()

        shp = (self.n_heads, batch_size, graph_size, -1)
        shp_v = (2, self.n_heads, batch_size, graph_size, -1)

        h_node = h_node_in.contiguous().view(-1, input_dim)
        h_pos = h_pos_in.contiguous().view(-1, input_dim)

        Q_node = torch.matmul(h_node, self.W_query_node).view(shp)
        Q_pos = torch.matmul(h_pos, self.W_query_pos).view(shp)

        K_node = torch.matmul(h_node, self.W_key_node).view(shp)
        K_pos = torch.matmul(h_pos, self.W_key_pos).view(shp)

        V_node = torch.matmul(h_node, self.W_val_node).view(shp_v)
        V_pos = torch.matmul(h_pos, self.W_val_pos).view(shp_v)

        node_correlations = self.norm_factor * torch.matmul(
            Q_node, K_node.transpose(2, 3)
        )
        pos_correlations = self.norm_factor * torch.matmul(Q_pos, K_pos.transpose(2, 3))
        attn1 = F.softmax(node_correlations, dim=-1)  # head, bs, n, n
        attn2 = F.softmax(pos_correlations, dim=-1)  # head, bs, n, n

        heads_node_1 = torch.matmul(attn1, V_node[0])  # self-attn
        heads_node_2 = torch.matmul(attn2, V_node[1])  # cross-aspect ref attn

        heads_pos_1 = torch.matmul(attn1, V_pos[0])  # cross-aspect ref attn
        heads_pos_2 = torch.matmul(attn2, V_pos[1])  # self-attn

        heads_node = torch.cat((heads_node_1, heads_node_2), -1)
        heads_pos = torch.cat((heads_pos_1, heads_pos_2), -1)

        out_node = torch.mm(
            heads_node.permute(1, 2, 0, 3)
            .contiguous()
            .view(-1, self.n_heads * 2 * self.val_dim),
            self.W_out_node.view(-1, self.embed_dim),
        ).view(batch_size, graph_size, self.embed_dim)

        out_pos = torch.mm(
            heads_pos.permute(1, 2, 0, 3)
            .contiguous()
            .view(-1, self.n_heads * 2 * self.val_dim),
            self.W_out_pos.view(-1, self.embed_dim),
        ).view(batch_size, graph_size, self.embed_dim)

        return out_node, out_pos  # dual-aspect representation (NFEs, PFEs)


class MultiHeadCompat(nn.Module):
    def __init__(self, n_heads, input_dim, embed_dim=None, val_dim=None, key_dim=None):
        super(MultiHeadCompat, self).__init__()

        if val_dim is None:
            val_dim = embed_dim // n_heads
        if key_dim is None:
            key_dim = val_dim

        self.n_heads = n_heads
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.val_dim = val_dim
        self.key_dim = key_dim

        self.norm_factor = 1 / math.sqrt(1 * key_dim)

        self.W_query = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_key = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))

        self.init_parameters()

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, h=None, mask=None):
        if h is None:
            h = q  # compute self-attention

        batch_size, graph_size, input_dim = h.size()
        n_query = q.size(1)

        hflat = h.contiguous().view(-1, input_dim)
        qflat = q.contiguous().view(-1, input_dim)

        shp = (self.n_heads, batch_size, graph_size, -1)
        shp_q = (self.n_heads, batch_size, n_query, -1)

        Q = torch.matmul(qflat, self.W_query).view(shp_q)
        K = torch.matmul(hflat, self.W_key).view(shp)

        compatibility = torch.matmul(Q, K.transpose(2, 3))

        return self.norm_factor * compatibility


class MultiHeadDecoder(nn.Module):
    def __init__(self, n_heads, input_dim, embed_dim=None, val_dim=None, key_dim=None):
        super(MultiHeadDecoder, self).__init__()
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.input_dim = input_dim

        self.compater_node = MultiHeadCompat(
            n_heads, embed_dim, embed_dim, embed_dim, key_dim
        )

        self.compater_pos = MultiHeadCompat(
            n_heads, embed_dim, embed_dim, embed_dim, key_dim
        )

        self.project_graph_pos = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.project_graph_node = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.project_node_pos = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.project_node_node = nn.Linear(self.embed_dim, self.embed_dim, bias=False)

        self.value_head = MLP(self.n_heads * 2, 32, 32, 1)

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, h_em, pos_em, solving_state_for_net):

        batch_size, graph_size, dim = h_em.size()

        h_node_refined = self.project_node_node(h_em) + self.project_graph_node(
            h_em.max(1)[0]
        )[:, None, :].expand(batch_size, graph_size, dim)
        h_pos_refined = self.project_node_pos(pos_em) + self.project_graph_pos(
            pos_em.max(1)[0]
        )[:, None, :].expand(batch_size, graph_size, dim)

        compatibility = torch.zeros(
            (batch_size, graph_size, graph_size, self.n_heads * 2),
            device=h_node_refined.device,
        )
        compatibility[:, :, :, : self.n_heads] = self.compater_pos(
            h_pos_refined
        ).permute(1, 2, 3, 0)
        compatibility[:, :, :, self.n_heads :] = self.compater_node(
            h_node_refined
        ).permute(1, 2, 3, 0)

        return self.value_head(compatibility).squeeze(-1)


class MultiHeadEncoder(nn.Module):
    def __init__(
        self,
        n_heads,
        embed_dim,
        feed_forward_hidden,
        normalization="layer",
    ):
        super(MultiHeadEncoder, self).__init__()

        self.MHA_sublayer = MultiHeadAttentionsubLayer(
            n_heads,
            embed_dim,
            feed_forward_hidden,
            normalization=normalization,
        )

        self.FFandNorm_sublayer = FFandNormsubLayer(
            n_heads,
            embed_dim,
            feed_forward_hidden,
            normalization=normalization,
        )

    def forward(self, input1, input2):
        out1, out2 = self.MHA_sublayer(input1, input2)
        return self.FFandNorm_sublayer(out1, out2)


class MultiHeadAttentionsubLayer(nn.Module):
    def __init__(
        self,
        n_heads,
        embed_dim,
        feed_forward_hidden,
        normalization="layer",
    ):
        super(MultiHeadAttentionsubLayer, self).__init__()

        self.MHA = MultiHeadAttention(n_heads, input_dim=embed_dim, embed_dim=embed_dim)

        self.Norm = Normalization(embed_dim, normalization)

    def forward(self, input1, input2):
        out1, out2 = self.MHA(input1, input2)

        return self.Norm(out1 + input1), self.Norm(out2 + input2)


class FFandNormsubLayer(nn.Module):
    def __init__(
        self,
        n_heads,
        embed_dim,
        feed_forward_hidden,
        normalization="layer",
    ):
        super(FFandNormsubLayer, self).__init__()

        self.FF1 = (
            nn.Sequential(
                nn.Linear(embed_dim, feed_forward_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(feed_forward_hidden, embed_dim),
            )
            if feed_forward_hidden > 0
            else nn.Linear(embed_dim, embed_dim)
        )

        self.FF2 = (
            nn.Sequential(
                nn.Linear(embed_dim, feed_forward_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(feed_forward_hidden, embed_dim),
            )
            if feed_forward_hidden > 0
            else nn.Linear(embed_dim, embed_dim)
        )

        self.Norm = Normalization(embed_dim, normalization)

    def forward(self, input1, input2):

        out1 = self.FF1(input1)
        out2 = self.FF2(input2)

        return self.Norm(out1 + input1), self.Norm(out2 + input2)


class EmbeddingNet(nn.Module):
    def __init__(
        self,
        node_dim,
        embedding_dim,
        seq_length,
    ):
        super(EmbeddingNet, self).__init__()
        self.node_dim = node_dim
        self.embedding_dim = embedding_dim
        self.embedder = nn.Linear(node_dim, embedding_dim, bias=False)

        self.pattern = self.Cyclic_Positional_Encoding(seq_length, embedding_dim)

    def init_parameters(self):

        for param in self.parameters():
            stdv = 1.0 / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def basesin(self, x, T, fai=0):
        return np.sin(2 * np.pi / T * np.abs(np.mod(x, 2 * T) - T) + fai)

    def basecos(self, x, T, fai=0):
        return np.cos(2 * np.pi / T * np.abs(np.mod(x, 2 * T) - T) + fai)

    def Cyclic_Positional_Encoding(
        self, n_position, emb_dim, mean_pooling=True, target_size=None
    ):

        Td_set = np.linspace(
            np.power(n_position, 1 / (emb_dim // 2)),
            n_position,
            emb_dim // 2,
            dtype="int",
        )
        x = np.zeros((n_position, emb_dim))

        for i in range(emb_dim):
            Td = (
                Td_set[i // 3 * 3 + 1]
                if (i // 3 * 3 + 1) < (emb_dim // 2)
                else Td_set[-1]
            )
            fai = (
                0
                if i <= (emb_dim // 2)
                else 2 * np.pi * ((-i + (emb_dim // 2)) / (emb_dim // 2))
            )
            longer_pattern = np.arange(0, np.ceil((n_position) / Td) * Td, 0.01)
            if i % 2 == 1:
                x[:, i] = self.basecos(longer_pattern, Td, fai)[
                    np.linspace(
                        0, len(longer_pattern), n_position, dtype="int", endpoint=False
                    )
                ]
            else:
                x[:, i] = self.basesin(longer_pattern, Td, fai)[
                    np.linspace(
                        0, len(longer_pattern), n_position, dtype="int", endpoint=False
                    )
                ]

        pattern = torch.from_numpy(x).type(torch.FloatTensor)
        pattern_sum = torch.zeros_like(pattern)

        if target_size is not None:
            pattern = pattern[np.ceil(np.linspace(0, n_position - 1, target_size))]
            pattern_sum = torch.zeros_like(pattern)
            n_position = target_size

        arange = torch.arange(n_position)
        pooling = [0] if not mean_pooling else [-2, -1, 0, 1, 2]
        time = 0
        for i in pooling:
            time += 1
            index = (arange + i + n_position) % n_position
            pattern_sum += pattern.gather(0, index.view(-1, 1).expand_as(pattern))
        pattern = 1.0 / time * pattern_sum - pattern.mean(0)

        return pattern

    def position_encoding(self, solutions, embedding_dim, visited_time):

        batch_size, seq_length = solutions.size()
        arange = torch.arange(batch_size)

        CPE_embeddings = (
            self.pattern.expand(batch_size, seq_length, embedding_dim)
            .clone()
            .to(solutions.device)
        )

        if visited_time is None:
            visited_time = torch.zeros(
                (batch_size, seq_length), device=solutions.device
            )
            pre = torch.zeros((batch_size), device=solutions.device).long()
            for i in range(seq_length):
                visited_time[arange, solutions[arange, pre]] = i + 1
                pre = solutions[arange, pre]
        index = (
            (visited_time % seq_length)
            .long()
            .unsqueeze(-1)
            .expand(batch_size, seq_length, embedding_dim)
        )

        return torch.gather(CPE_embeddings, 1, index), visited_time.long()

    def forward(self, x, solutions, visited_time=None):
        PFEs, visited_time = self.position_encoding(
            solutions, self.embedding_dim, visited_time
        )
        NFEs = self.embedder(x)
        return NFEs, PFEs, visited_time
