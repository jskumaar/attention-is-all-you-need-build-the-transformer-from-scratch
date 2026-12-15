"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    # TODO: build a token-to-id dict with specials first, then corpus tokens in first-seen order.
    
    token_id_dict = {}
    id_counter = 0

    for tkn in specials:
        token_id_dict[tkn] = id_counter
        id_counter += 1

    for sentence in sentences:
        for tkn in sentence.split():
            if tkn not in token_id_dict:
                token_id_dict[tkn] = id_counter
                id_counter += 1

    return token_id_dict

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    
    return {v: k for k, v in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    # TODO: convert whitespace tokens of `sentence` to ids via `token_to_id`, using `unk_token`'s id for OOV
    
    ids = []
    unk_id = token_to_id[unk_token]      

    for tkn in sentence.split():
        if tkn in token_to_id:
            ids.append(token_to_id[tkn])
        else:
            ids.append(unk_id)


    return ids

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    # TODO: map each id in ids to its token string via id_to_token and return the list
    return [id_to_token[id] for id in ids]

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    # TODO: return a list of length exactly max_len, padding with pad_id or truncating.
    

    N = len(ids)

    if N >= max_len:
        return list(ids[:max_len])

    return list(ids) + [pad_id]*(max_len-N)

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    """Stack a list of equal-length padded id sequences into a 2D LongTensor batch."""
    # TODO: stack padded id sequences into a (B, L) torch.long tensor


    return torch.tensor(padded_sequences, dtype=torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    """Scale a token embedding tensor by sqrt(d_model)."""
    # TODO: rescale embeddings by sqrt(d_model) as in the original Transformer paper
    return embeddings * math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    # TODO: return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    
    exp = torch.arange(0, d_model, 2, dtype=torch.float32)

    return torch.exp(exp * -math.log(10000) / d_model)

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    """Return a (max_len, 1) float tensor of [0, 1, ..., max_len-1]."""
    # TODO: build a column vector of position indices from 0 to max_len-1
    return torch.arange(0, max_len, 1, dtype=torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    """Fill even feature indices of pe with sin(position * div_term)."""
    
    # TODO: write sin(position * div_term) into the even-indexed columns of pe and return it
    
    pe[:,0::2] = torch.sin(position * div_term)

    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    # TODO: fill the odd-indexed columns of pe with cos(position * div_term)
    
    pe[:,1::2] = torch.cos(position * div_term)

    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    """Assemble the (max_len, d_model) sinusoidal positional encoding matrix."""
    # TODO: build the (max_len, d_model) sinusoidal positional encoding matrix
    
    div_term = compute_positional_div_term(d_model)
    positions = build_position_index_column(max_len)

    pe = torch.zeros(max_len, d_model, dtype=torch.float32)

    pe = fill_even_indices_with_sin(pe, positions, div_term)
    pe = fill_odd_indices_with_cos(pe, positions, div_term)
    
    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    # TODO: add the first L rows of positional_encoding to embedded_batch and return the sum.
    L = embedded_batch.shape[1]
    return embedded_batch + positional_encoding[:L, :]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    """Return a (B, 1, 1, L) bool mask: True where token_ids != pad_id."""
    # TODO: build a boolean mask marking non-pad positions, shaped for broadcasting against attention scores
    
    return (token_ids!=pad_id)[:, None, None, :]

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    """Return a (1, 1, seq_len, seq_len) bool mask, True on and below diagonal."""
    # TODO: build a lower-triangular boolean causal mask of shape (1, 1, seq_len, seq_len)
    
    pad = torch.zeros(seq_len, seq_len, dtype=torch.bool)

    for i in range(seq_len):
        pad[i, :i+1] = True

    return pad[None, None, :, :]

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    # TODO: combine a (B,1,1,L) padding mask with a (1,1,L,L) causal mask into (B,1,L,L).
    
    return padding_mask & causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    """Compute raw attention scores Q @ K^T over the last two dimensions."""
    # TODO: matmul query with the transpose of key over the last two axes
    
    return (query @ key.transpose(-1, -2))

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    # TODO: divide raw attention scores by sqrt(d_k) to stabilize softmax inputs
    return scores/math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    """Set entries of scores where mask is False to -inf."""
    # TODO: replace blocked positions of scores with negative infinity
    return scores.masked_fill(~mask, float("-inf"))

# Step 20 - softmax_attention_weights
import torch
import torch.nn.functional as F

def softmax_attention_weights(masked_scores):
    # TODO: softmax over the last axis, zeroing rows that are entirely -inf
    
    softmax = F.softmax(masked_scores, dim=-1)

    fully_masked = torch.isneginf(masked_scores).all(dim=-1, keepdim=True)


    return softmax.masked_fill(fully_masked, 0.0)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    """Multiply attention weights by the value matrix to produce context vectors."""
    # TODO: combine attention weights (..., Lq, Lk) with value (..., Lk, d_v)
    
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    """Run scaled dot-product attention; return (context, attention_weights)."""
    # TODO: chain raw scores, scale by sqrt(d_k), optionally mask, softmax, then mix values
    d_k = query.shape[-1]
    
    scores = compute_raw_attention_scores(query, key)       # (B, h, L_q, L_k)
    scores = scale_attention_scores(scores, d_k)

    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)

    weights = softmax_attention_weights(scores)  

    context = apply_attention_weights_to_values(weights, value)

    return context, weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    # TODO: reshape (B, L, d_model) into (B, L, num_heads, d_model // num_heads)
    
    return tensor.reshape(tensor.shape[0], tensor.shape[1], num_heads, tensor.shape[2]//num_heads)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    # TODO: rearrange (B, L, num_heads, d_k) into (B, num_heads, L, d_k).
    
    return split_tensor.transpose(1, 2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    # TODO: merge the head axis back into the feature axis to reconstruct d_model
    
    B = multi_head_tensor.shape[0]
    num_heads = multi_head_tensor.shape[1]
    L = multi_head_tensor.shape[2]
    d_k = multi_head_tensor.shape[3]


    return multi_head_tensor.transpose(1,2).reshape(B, L, num_heads*d_k)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    # TODO: return x @ weight^T + bias (bias may be None) with shape (..., out_features)
    
    if bias is None:
        return x @ weight.transpose(-1, -2)
    
    return x @ weight.transpose(-1, -2) + bias

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    # TODO: project x into separate query, key, and value tensors via three linear layers
    
    return apply_linear_projection(x, w_q, b_q), apply_linear_projection(x, w_k, b_k), apply_linear_projection(x, w_v, b_v)

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: split each of q, k, v into (B, num_heads, L, d_k) and return as a tuple
    
    q_h = transpose_heads_before_sequence(split_last_dim_into_heads(q, num_heads))
    k_h = transpose_heads_before_sequence(split_last_dim_into_heads(k, num_heads))
    v_h = transpose_heads_before_sequence(split_last_dim_into_heads(v, num_heads))

    return q_h, k_h, v_h

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    # TODO: run scaled dot-product attention over per-head Q, K, V and return (context, weights)
    
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    # TODO: merge the head axis back into d_model and apply the output linear projection.
    
    if b_o is None:
        return merge_heads_back_to_model_dim(context) @ w_o.transpose(-1,-2)
    
    return merge_heads_back_to_model_dim(context) @ w_o.transpose(-1,-2) + b_o

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    # TODO: project Q/K/V, split into heads, run scaled dot-product attention, merge heads, output projection.
    
    # project, split into heads, scaled dot product, combine heads, output projection


    # linear projection of query, key, value (linear transformation)    
    q, k, v = apply_linear_projection(query, w_q, None), apply_linear_projection(key, w_k, None), apply_linear_projection(value, w_v, None)
        
    # split into multi-heads
    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)

    # attention - context and weights
    context, _ = scaled_dot_product_attention(q_h, k_h, v_h, mask)

    return merge_heads_and_project_output(context, w_o, None)

# Step 32 - apply_ffn_first_linear_and_relu
import torch.nn.functional as F


def apply_ffn_first_linear_and_relu(x, w1, b1):
    # TODO: project x by w1, add b1, then apply a ReLU activation.
    
    y = x @ w1 + b1

    return F.relu(y)

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    # TODO: project hidden (..., d_ff) back to (..., d_model) via w2 and b2.
    
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    # TODO: compose the two FFN linears with a ReLU in between, returning shape (B, T, d_model).
    
    return apply_ffn_second_linear(apply_ffn_first_linear_and_relu(x, w1, b1), w2, b2)

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    # TODO: return (mean, variance) reduced over the last dim with shape (..., 1)
    
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)

    return mean, var

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    # TODO: standardize x along the last axis then apply gamma and beta affine transform
    
    mean, var = compute_layer_norm_mean_and_variance(x)

    x_hat = (x-mean)/torch.sqrt(var + eps)

    return x_hat * gamma + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    # TODO: combine the residual with the sublayer output and layer-normalize the result.
    
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
import torch.nn.functional as F

def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    # TODO: multiply x by the boolean keep_mask and rescale by 1/keep_prob.
    
    return x * keep_mask / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head self-attention on x and wrap with residual add-and-norm.
    
    s_out = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)

    return apply_residual_add_and_norm(x, s_out, gamma, beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on x and wrap it with residual add-and-norm.
    
    return apply_residual_add_and_norm(x, position_wise_feed_forward_network(x, w1, b1, w2, b2), gamma, beta)

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    # TODO: chain the self-attention sublayer and the feed-forward sublayer using layer_params.
    
    w_q, w_k, w_v, w_o = layer_params['w_q'], layer_params['w_k'], layer_params['w_v'], layer_params['w_o']

    attn_g, attn_b, ffn_g, ffn_b = layer_params['attn_gamma'], layer_params['attn_beta'], layer_params['ffn_gamma'], layer_params['ffn_beta']

    w1, b1, w2, b2 = layer_params['w1'], layer_params['b1'], layer_params['w2'], layer_params['b2']

    attn_context = encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, attn_g, attn_b, num_heads, src_mask)

    return encoder_layer_feed_forward_sublayer(attn_context, w1, b1, w2, b2, ffn_g, ffn_b)

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    # TODO: sequentially apply each encoder layer to the running hidden state and return the final tensor.
    
    encoder_context = x.clone()

    for layer_params in encoder_layer_params_list:

        encoder_context = assemble_encoder_layer(encoder_context, layer_params, num_heads, src_mask)
    
    return encoder_context

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    # TODO: run masked multi-head self-attention on y and wrap with residual add-and-norm.
    
    return apply_residual_add_and_norm(y, assemble_multi_head_attention_forward(y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask), gamma, beta)

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    # TODO: run multi-head cross-attention (Q from y, K/V from encoder_output) and wrap with add-and-norm
    if src_mask is not None and src_mask.dim() == 2:
        src_mask = src_mask[:, None, None, :]  
    return apply_residual_add_and_norm(y, assemble_multi_head_attention_forward(y, encoder_output, encoder_output, w_q, w_k, w_v, w_o, num_heads, src_mask), gamma, beta)

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    # TODO: run the position-wise FFN on y and wrap it with residual add-and-norm
    
    return apply_residual_add_and_norm(y, position_wise_feed_forward_network(y, w1, b1, w2, b2), gamma, beta)

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    # TODO: chain the three decoder sublayers using params from layer_params.
    

    w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta = layer_params['w_q_self'], layer_params['w_k_self'], layer_params['w_v_self'], layer_params['w_o_self'], layer_params['self_gamma'], layer_params['self_beta']
    w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta = layer_params['w_q_cross'], layer_params['w_k_cross'], layer_params['w_v_cross'], layer_params['w_o_cross'], layer_params['cross_gamma'], layer_params['cross_beta']
    w1, b1, w2, b2, ffn_gamma, ffn_beta = layer_params['w1'], layer_params['b1'], layer_params['w2'], layer_params['b2'], layer_params['ffn_gamma'], layer_params['ffn_beta']

    attn_ms = decoder_layer_masked_self_attention_sublayer(y, w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta, num_heads, tgt_mask)

    attn_cs = decoder_layer_cross_attention_sublayer(attn_ms, encoder_output, w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta, num_heads, src_mask)

    return decoder_layer_feed_forward_sublayer(attn_cs, w1, b1, w2, b2, ffn_gamma, ffn_beta)

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    # TODO: sequentially apply each decoder layer to the running target hidden state.
    
    decoder_output = y.clone()

    for layer_params in decoder_layer_params_list:

        decoder_output = assemble_decoder_layer(decoder_output, encoder_output, layer_params, num_heads, src_mask, tgt_mask)

    return decoder_output

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    # TODO: project decoder hidden states (B, T, D) to vocabulary logits (B, T, V).
    
    if output_projection_bias is None:
        return decoder_output @ output_projection_weight.transpose(0, 1)
    return decoder_output @ output_projection_weight.transpose(0, 1) + output_projection_bias

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    # TODO: return an output projection weight tied to the token embedding matrix
    
    return token_embedding_weight.transpose(0,1)

# Step 50 - apply_log_softmax_over_vocab
import torch.nn.functional as F

def apply_log_softmax_over_vocab(logits):
    # TODO: Convert decoder logits (B, T, V) into log probabilities over the vocabulary axis.

    return F.log_softmax(logits, dim=-1)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    # model_params keys: src_embedding, tgt_embedding, encoder_layers, decoder_layers, output_projection
    # TODO: embed src with src_embedding and tgt with tgt_embedding, add PE, build masks,
    #       run encoder/decoder, project to log probs.
    
    d_model = model_params['src_embedding'].shape[-1]
    
    S = src_ids.shape[1]     # source length, e.g. 3 for [[1, 2, 3]]
    T = tgt_ids.shape[1]     # target length, e.g. 2 for [[2, 3]]

    max_len = max(S, T)

    x = model_params['src_embedding'][src_ids]
    y = model_params['tgt_embedding'][tgt_ids]

    x = scale_embeddings_by_sqrt_d_model(x, d_model)
    y = scale_embeddings_by_sqrt_d_model(y, d_model)

    # position encoding
    pe = build_sinusoidal_positional_encoding(max_len, d_model)
    x = add_positional_encoding_to_embeddings(x, pe)
    y = add_positional_encoding_to_embeddings(y, pe)

    # masks
    src_mask = build_padding_mask(src_ids, pad_id)
    tgt_mask = combine_padding_and_causal_masks(build_padding_mask(tgt_ids, pad_id), build_causal_mask(T))

    # encoder/decoder
    memory = stack_encoder_layers(x, model_params['encoder_layers'], num_heads, src_mask)
    decoder_output = stack_decoder_layers(y, memory, model_params['decoder_layers'], num_heads, src_mask, tgt_mask)

    # projection
    logits = apply_final_output_projection(decoder_output, model_params['output_projection'])
    prob = apply_log_softmax_over_vocab(logits)


    return prob

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    """Return a dict of leaf tensors with requires_grad=True for one encoder layer."""
    # TODO: allocate w_q, w_k, w_v, w_o, w1, b1, w2, b2, attn_gamma, attn_beta, ffn_gamma, ffn_beta.
    
    assert d_model % num_heads == 0, f"d_model={d_model} not divisible by num_heads={num_heads}"        


    def weight(fan_in, fan_out):

        return (torch.randn(fan_in, fan_out)/math.sqrt(fan_in)).requires_grad_()

    def zeros(d):

        return torch.zeros(d, requires_grad = True)

    def ones(d):

        return torch.ones(d, requires_grad=True)


    return {'w_q': weight(d_model, d_model), 
            'w_k': weight(d_model, d_model), 
            'w_v': weight(d_model, d_model), 
            'w_o': weight(d_model, d_model),
            'w1': weight(d_model, d_ff), 
            'w2': weight(d_ff, d_model), 
            'b1': zeros(d_ff), 
            'b2': zeros(d_model), 
            'attn_gamma': ones(d_model), 
            'attn_beta': zeros(d_model),
            'ffn_gamma': ones(d_model), 
            'ffn_beta': zeros(d_model)}

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    # TODO: return a dict of requires_grad tensors for one decoder layer
    assert d_model % num_heads == 0, f"d_model={d_model} not divisible by num_heads={num_heads}"        

    def weight(fan_in, fan_out):

        return (torch.randn(fan_in, fan_out)/math.sqrt(fan_in)).requires_grad_()

    def zeros(d):

        return torch.zeros(d, requires_grad = True)

    def ones(d):

        return torch.ones(d, requires_grad=True)


    return {'w_q_self': weight(d_model, d_model), 
            'w_k_self': weight(d_model, d_model),
            'w_v_self': weight(d_model, d_model), 
            'w_o_self': weight(d_model, d_model), 
            'w_q_cross': weight(d_model, d_model), 
            'w_k_cross': weight(d_model, d_model), 
            'w_v_cross': weight(d_model, d_model),
            'w_o_cross': weight(d_model, d_model), 
            'w1': weight(d_model, d_ff), 
            'b1': zeros(d_ff), 
            'w2': weight(d_ff, d_model), 
            'b2': zeros(d_model), 
            'self_gamma': ones(d_model), 
            'self_beta': zeros(d_model), 
            'cross_gamma': ones(d_model), 
            'cross_beta': zeros(d_model), 
            'ffn_gamma': ones(d_model), 
            'ffn_beta': zeros(d_model)}

# Step 54 - init_embedding_and_projection_parameters (not yet solved)
# TODO: implement

# Step 55 - collect_model_parameters_into_list (not yet solved)
# TODO: implement

# Step 56 - shift_targets_right_with_start_token (not yet solved)
# TODO: implement

# Step 57 - compute_noam_learning_rate (not yet solved)
# TODO: implement

# Step 58 - build_uniform_smoothing_distribution (not yet solved)
# TODO: implement

# Step 59 - set_confidence_on_gold_tokens (not yet solved)
# TODO: implement

# Step 60 - zero_pad_column_and_pad_token_rows (not yet solved)
# TODO: implement

# Step 61 - compute_label_smoothed_kl_loss (not yet solved)
# TODO: implement

# Step 62 - average_loss_over_non_pad_tokens (not yet solved)
# TODO: implement

# Step 63 - compute_token_accuracy_ignoring_pad (not yet solved)
# TODO: implement

# Step 64 - initialize_adam_optimizer_state (not yet solved)
# TODO: implement

# Step 65 - update_adam_first_moment (not yet solved)
# TODO: implement

# Step 66 - update_adam_second_moment (not yet solved)
# TODO: implement

# Step 67 - apply_adam_bias_correction (not yet solved)
# TODO: implement

# Step 68 - compute_adam_parameter_update (not yet solved)
# TODO: implement

# Step 69 - apply_adam_step_to_all_parameters (not yet solved)
# TODO: implement

# Step 70 - zero_all_parameter_gradients (not yet solved)
# TODO: implement

# Step 71 - compute_batch_training_loss (not yet solved)
# TODO: implement

# Step 72 - run_training_step_with_backprop (not yet solved)
# TODO: implement

# Step 73 - run_training_loop_for_steps (not yet solved)
# TODO: implement

# Step 74 - pick_next_token_by_argmax (not yet solved)
# TODO: implement

# Step 75 - compute_length_penalty (not yet solved)
# TODO: implement

# Step 76 - compute_candidate_scores (not yet solved)
# TODO: implement

# Step 77 - select_top_k_candidates (not yet solved)
# TODO: implement

# Step 78 - append_tokens_to_beam_sequences (not yet solved)
# TODO: implement

# Step 79 - mark_finished_beams (not yet solved)
# TODO: implement

# Step 80 - select_best_finished_beam (not yet solved)
# TODO: implement

