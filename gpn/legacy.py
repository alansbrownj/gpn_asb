import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, MSELoss, BCEWithLogitsLoss
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    PretrainedConfig,
    PreTrainedModel,
)
from transformers.activations import ACT2FN
from transformers.modeling_outputs import (
    BaseModelOutput,
    MaskedLMOutput,
    SequenceClassifierOutput,
)
from typing import Optional, Tuple, Union

from transformers import RoFormerConfig, RoFormerModel, RoFormerForMaskedLM
from transformers.models.roformer.modeling_roformer import (
    RoFormerEncoder,
    RoFormerOnlyMLMHead,
    RoFormerSinusoidalPositionalEmbedding,
)


class GPNEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        assert config.vocab_size + config.n_aux_features <= config.hidden_size

    def forward(self, input_ids=None, input_probs=None, aux_features=None):
        if input_ids is not None:
            # print("input_ids shape:", input_ids.shape)
            res = F.one_hot(input_ids, num_classes=self.config.hidden_size).float()
            # print(f"After one-hot embedding: shape {res.shape}, non-zeros: {res.nonzero().size(0)} / {res.numel()}")
            # print(res[0, :, : self.config.vocab_size])
        elif input_probs is not None:
            # print("input_probs shape:", input_probs.shape)
            res = F.pad(input_probs, (0, self.config.hidden_size - self.config.vocab_size))
        if aux_features is not None:
            # print("aux_features shape:", aux_features.shape)
            if self.config.aux_features_vocab_size is not None:
                aux_features = (
                    F.one_hot(
                        aux_features.long(), num_classes=self.config.aux_features_vocab_size
                    )
                    .reshape(input_ids.shape[0], input_ids.shape[1], -1)
                    .float()
                )
            res[
                :, :, self.config.vocab_size : self.config.vocab_size + self.config.n_aux_features
            ] = aux_features
        return res


def compute_loss(logits, labels, output_probs, loss_weight, vocab_size):
    loss = None
    if labels is not None and loss_weight is None:
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, vocab_size), labels.view(-1))
    elif labels is not None and loss_weight is not None:
        loss_fct = CrossEntropyLoss(reduction="none")
        labels = labels.view(-1)
        loss = loss_fct(
            logits.view(-1, vocab_size), labels
        )  # what if we first exclude the ones with -100??
        loss_weight = loss_weight.view(-1)
        loss_weight[labels == -100] = 0.0
        loss = (loss * loss_weight / loss_weight.sum()).sum()
    elif output_probs is not None:
        loss_fct = CrossEntropyLoss(reduction="none")
        output_probs = output_probs.view(-1, vocab_size)
        exclude = (output_probs == 0.0).all(dim=-1)
        output_probs = output_probs[~exclude]
        logits = logits.view(-1, vocab_size)[~exclude]
        loss_weight = loss_weight.view(-1)[~exclude]
        loss = loss_fct(logits, output_probs)
        loss = (loss * loss_weight / loss_weight.sum()).sum()
    return loss


class MLMHead(nn.Module):
    def __init__(
        self,
        config,
    ):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.GELU(),
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.vocab_size),
        )

    def forward(self, hidden_state):
        return self.decoder(hidden_state)


class ClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size * 2, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        self.config = config

    def forward(self, features, **kwargs):
        # x = features.mean(axis=1)  # mean pooling
        # x = features.max(axis=1).values  # max pooling
        ## testing mean max pooling, make sure to change the self.dense to match
        x_mean = features.mean(axis=1)
        x_max = features.max(axis=1).values
        x = torch.cat([x_mean, x_max], dim=1) # size should be (B, H*2)
        x = self.dropout(x)
        x = self.dense(x)
        x = ACT2FN[self.config.hidden_act](x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

class ClassificationHead_mean_pooling(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        self.config = config

    def forward(self, features, **kwargs):
        x = features.mean(axis=1)  # mean pooling
        x = self.dropout(x)
        x = self.dense(x)
        x = ACT2FN[self.config.hidden_act](x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

class LSTMClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        if config.seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {config.seq_len}")
        if config.lstm_pool_size <= 0:
            raise ValueError(f"lstm_pool_size must be > 0, got {config.lstm_pool_size}")
        if config.lstm_pool_stride <= 0:
            raise ValueError(f"lstm_pool_stride must be > 0, got {config.lstm_pool_stride}")

        lstm_reduced_len = ((config.seq_len - config.lstm_pool_size) // config.lstm_pool_stride) + 1
        if lstm_reduced_len <= 0:
            raise ValueError(
                "Invalid LSTM pooling configuration: "
                f"seq_len={config.seq_len}, "
                f"lstm_pool_size={config.lstm_pool_size}, "
                f"lstm_pool_stride={config.lstm_pool_stride}"
            )

        flatten_dim = lstm_reduced_len * config.hidden_size
        self.pre_lstm_pool = nn.MaxPool1d(
            kernel_size=config.lstm_pool_size,
            stride=config.lstm_pool_stride,
        )
        self.flatten = nn.Flatten(start_dim=1)
        self.norm = nn.LayerNorm(flatten_dim)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.dense = nn.Linear(flatten_dim, config.hidden_size)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)
        self.lstm = nn.LSTM(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size // 2, #bidirectional LSTM should double the size, so this returns it. But I could probably also leave it as is and just double the size of the dense layer.
            num_layers=1,
            bias=True,
            batch_first=True,
            bidirectional=True
        )

        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.zero_()
        # initialize the output projection layer to zero to prevent explosion early on. 
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, features, **kwargs):
        pooled_features = self.pre_lstm_pool(features.transpose(1, 2)).transpose(1, 2)
        # LSTM is numerically unstable in fp16 for long sequences — run in fp32
        with torch.amp.autocast("cuda", enabled=False):
            lstm_out, _ = self.lstm(pooled_features.float())  # lstm_out: (B, L_reduced, H)
        x = self.flatten(lstm_out.contiguous())
        x = self.norm(x)
        x = self.dropout(x)
        x = self.dense(x)
        x = ACT2FN[self.config.hidden_act](x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x

## Tried a new classification head with attention pooling + max pooling, but it didn't improve performance, so sticking to the simpler max pooling head for now. Can revisit later if we want to squeeze more performance out.
# class ClassificationHead(nn.Module):
#     """Head for sentence-level classification tasks."""

#     def __init__(self, config):
#         super().__init__()
#         hidden_size = config.hidden_size
#         bottleneck = max(1, hidden_size // 4)
#         self.ln = nn.LayerNorm(hidden_size)
#         self.attn = nn.Sequential(
#             nn.Linear(hidden_size, bottleneck),
#             nn.Tanh(),
#             nn.Linear(bottleneck, 1, bias=False),
#         )
#         self.dropout = nn.Dropout(config.hidden_dropout_prob)
#         self.dense = nn.Linear(hidden_size * 2, hidden_size)
#         self.out_proj = nn.Linear(hidden_size, config.num_labels)

#         self.config = config

#     def forward(self, features, **kwargs):
#         # print("USING NEW CLASSIFICATION HEAD W05.3_XTuQB_2026-01-28-Wed")
#         x = self.ln(features)
#         attn_scores = self.attn(x)
#         attn_weights = torch.softmax(attn_scores, dim=1)
#         attn_pool = torch.sum(attn_weights * x, dim=1)
#         max_pool = x.max(axis=1).values
#         x = torch.cat([attn_pool, max_pool], dim=1)
#         x = self.dropout(x)
#         x = self.dense(x)
#         x = ACT2FN[self.config.hidden_act](x)
#         x = self.dropout(x)
#         x = self.out_proj(x)
#         return x


class ConvNetConfig(PretrainedConfig):
    model_type = "ConvNet"

    def __init__(
        self,
        vocab_size=7,
        hidden_size=512,
        n_layers=25,
        kernel_size=9,
        dilation_double_every=1,
        dilation_max=32,
        dilation_cycle=6,
        dilation_base=2,
        initializer_range=0.02,
        n_aux_features=0,
        aux_features_vocab_size=5,
        conv_dropout_p=0,
        seq_len=1000,
        lstm_pool_size=4,
        lstm_pool_stride=4,
        # for classification head:
        hidden_dropout_prob=0.4,
        hidden_act="gelu",
        regression_softplus=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.dilation_double_every = dilation_double_every
        self.dilation_max = dilation_max
        self.dilation_cycle = dilation_cycle
        self.dilation_base = dilation_base
        self.initializer_range = initializer_range
        self.n_aux_features = n_aux_features
        self.aux_features_vocab_size = aux_features_vocab_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.conv_dropout_p = conv_dropout_p
        self.seq_len = seq_len
        self.lstm_pool_size = lstm_pool_size
        self.lstm_pool_stride = lstm_pool_stride
        self.hidden_act = hidden_act
        self.regression_softplus = regression_softplus


class ConvNetPreTrainedModel(PreTrainedModel):
    config_class = ConvNetConfig
    base_model_prefix = "model"
    # supports_gradient_checkpointing = True
    _keys_to_ignore_on_load_missing = [r"position_ids"]

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)


class ConvNetModel(ConvNetPreTrainedModel):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super().__init__(config)
        self.config = config

        self.embedding = GPNEmbedding(config)

        self.dilation_schedule = get_dilation_schedule(config)
        self.encoder = nn.Sequential(
            *[
                ConvLayer(
                    hidden_size=config.hidden_size,
                    dropout_p=config.conv_dropout_p,
                    kernel_size=config.kernel_size,
                    dilation=self.dilation_schedule[i],
                )
                for i in range(config.n_layers)
            ]
        )
        self.post_init()
        self.debug_prints = False

    def forward(self, input_ids=None, input_probs=None, aux_features=None, **kwargs):
        x = self.embedding(
            input_ids=input_ids, input_probs=input_probs, aux_features=aux_features
        )
        if self.debug_prints:
            print(f"Post-embedding: {tuple(x.shape)}", flush=True)
        # x = self.encoder(x)
        for i, layer in enumerate(self.encoder):
            x = layer(x)
            if self.debug_prints:
                with torch.no_grad():
                    nz = torch.count_nonzero(x).item()
                    print(f"After layer {i}: shape {tuple(x.shape)}, "
                          f"non-zeros: {nz} / {x.numel()}", flush=True)
        return BaseModelOutput(last_hidden_state=x)


class ConvNetForMaskedLM(ConvNetPreTrainedModel):
    def __init__(
        self,
        config,
    ):
        super().__init__(config)
        self.config = config
        self.model = ConvNetModel(config)
        self.cls = MLMHead(config)
        self.post_init()

    def forward(self, labels=None, output_probs=None, loss_weight=None, **kwargs):
        hidden_state = self.model(**kwargs).last_hidden_state
        logits = self.cls(hidden_state)
        loss = compute_loss(
            logits, labels, output_probs, loss_weight, self.config.vocab_size
        )
        return MaskedLMOutput(
            loss=loss,
            logits=logits,
        )


class ConvNetForSequenceClassification(ConvNetPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.model = ConvNetModel(config)
        head = getattr(config, "classification_head", "lstm")
        if head == "mean_pooling":
            self.classifier = ClassificationHead_mean_pooling(config)
        elif head == "lstm":
            self.classifier = LSTMClassificationHead(config)
        else:
            raise ValueError(
                f"Unknown classification_head={head!r}; expected 'lstm' or 'mean_pooling'"
            )
        self.regression_softplus = config.regression_softplus

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        attention_mask=None,
        **kwargs,
    ) -> Union[SequenceClassifierOutput, Tuple[torch.Tensor]]:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size,)`, *optional*):
            Labels for computing the sequence classification/regression loss. Indices should be in `[0, ...,
            config.num_labels - 1]`. If `config.num_labels == 1` a regression loss is computed (Mean-Square loss), If
            `config.num_labels > 1` a classification loss is computed (Cross-Entropy).
        """
        hidden_state = self.model(input_ids=input_ids).last_hidden_state
        logits = self.classifier(hidden_state)
        if self.regression_softplus:
            logits = F.softplus(logits)

        loss = None
        if labels is not None:
            # print(f"labels shape: {labels.shape}", flush=True)
            # print(f"problem type: {self.config.problem_type}", flush=True)
            # print(f"num labels: {self.num_labels}", flush=True)
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = "regression"
                elif self.num_labels > 1 and (
                    labels.dtype == torch.long or labels.dtype == torch.int
                ):
                    self.config.problem_type = "single_label_classification"
                else:
                    self.config.problem_type = "multi_label_classification"

            if self.config.problem_type == "regression":
                loss_fct = MSELoss()
                if self.num_labels == 1:
                    loss = loss_fct(logits.squeeze(), labels.squeeze())
                else:
                    loss = loss_fct(logits, labels)
            elif self.config.problem_type == "single_label_classification":
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            elif self.config.problem_type == "multi_label_classification":
                loss_fct = BCEWithLogitsLoss()
                loss = loss_fct(logits, labels)

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )


class GPNRoFormerConfig(RoFormerConfig):
    model_type = "GPNRoFormer"

    def __init__(
        self,
        vocab_size=6,
        aux_features_vocab_size=5,
        n_aux_features=0,
        group_tokens=1,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.aux_features_vocab_size = aux_features_vocab_size
        self.n_aux_features = n_aux_features
        self.group_tokens = group_tokens


class GPNRoFormerPreTrainedModel(PreTrainedModel):
    config_class = GPNRoFormerConfig
    base_model_prefix = "model"

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, RoFormerSinusoidalPositionalEmbedding):
            pass
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, RoFormerEncoder):
            module.gradient_checkpointing = value


class GPNRoFormerModel(GPNRoFormerPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.embedding = GPNEmbedding(config)
        self.encoder = RoFormerEncoder(config)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, input_ids=None, input_probs=None, aux_features=None, **kwargs):
        x = self.embedding(
            input_ids=input_ids, input_probs=input_probs, aux_features=aux_features
        )
        x = self.encoder(x, **kwargs)
        return x


class GPNRoFormerForMaskedLM(GPNRoFormerPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        self.model = GPNRoFormerModel(config)
        self.cls = RoFormerOnlyMLMHead(config)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(self, labels=None, output_probs=None, loss_weight=None, **kwargs):
        hidden_state = self.model(**kwargs).last_hidden_state
        logits = self.cls(hidden_state)
        loss = compute_loss(
            logits, labels, output_probs, loss_weight, self.config.vocab_size
        )
        return MaskedLMOutput(
            loss=loss,
            logits=logits,
        )


class TransposeLayer(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()

    def forward(self, x):
        x = torch.transpose(x, 1, 2)
        return x


class ConvLayer(nn.Module):
    def __init__(
        self,
        hidden_size=None,
        dropout_p=0.0,
        **kwargs,
    ):
        super().__init__()
        self.resid_dropout = nn.Dropout(dropout_p)
        self.conv = nn.Sequential(
            TransposeLayer(),
            nn.Conv1d(
                in_channels=hidden_size,
                out_channels=hidden_size,
                padding="same",
                **kwargs,
            ),
            TransposeLayer(),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.LayerNorm(hidden_size),
        )

    def forward(self, x):
        # print(f"ConvLayer input: shape {x.shape}, non-zeros: {x.nonzero().size(0)} / {x.numel()}")
        x = x + self.resid_dropout(self.conv(x))
        # print(f"After conv: shape {x.shape}, non-zeros: {x.nonzero().size(0)} / {x.numel()}")
        x = x + self.resid_dropout(self.ffn(x))
        # print(f"After ffn: shape {x.shape}, non-zeros: {x.nonzero().size(0)} / {x.numel()}")
        return x


class OneHotEmbedding(nn.Module):
    def __init__(
        self,
        hidden_size=None,
    ):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, x):
        return F.one_hot(x, num_classes=self.hidden_size).float()


def get_dilation_schedule(config):
    return [
        min(
            config.dilation_max,
            config.dilation_base
            ** ((i % config.dilation_cycle) // config.dilation_double_every),
        )
        for i in range(config.n_layers)
    ]


class ConvNetEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dilation_schedule = get_dilation_schedule(config)
        self.layer = nn.Sequential(
            *[
                ConvLayer(
                    hidden_size=config.hidden_size,
                    dropout_p=config.conv_dropout_p,
                    kernel_size=config.kernel_size,
                    dilation=dilation_schedule[i],
                )
                for i in range(config.n_layers)
            ]
        )

    def forward(self, hidden_states):
        hidden_states = self.layer(hidden_states)
        return BaseModelOutput(last_hidden_state=hidden_states)
