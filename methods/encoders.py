import inspect
import torch
import torch.nn as nn
from typing import Any, Optional, Tuple, Union

from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers import AutoConfig, AutoModel

# [COMPAT PATCH #1 - transformers >= 4.35 / 5.x]
# `_expand_mask` was removed from `transformers.models.clip.modeling_clip`.
# Preserve the exact original 2D -> 4D additive attention mask expansion when unavailable.
try:
    from transformers.models.clip.modeling_clip import _expand_mask
except ImportError:
    def _expand_mask(mask: torch.Tensor, dtype: torch.dtype, tgt_len: Optional[int] = None) -> torch.Tensor:
        """Expands attention_mask from `[bsz, seq_len]` to `[bsz, 1, tgt_seq_len, src_seq_len]`."""
        bsz, src_len = mask.size()
        tgt_len = tgt_len if tgt_len is not None else src_len
        expanded_mask = mask[:, None, None, :].expand(bsz, 1, tgt_len, src_len).to(dtype)
        inverted_mask = 1.0 - expanded_mask
        return inverted_mask.masked_fill(inverted_mask.to(torch.bool), torch.finfo(dtype).min)


# [COMPAT PATCH #2 - transformers >= 4.35 / 5.x]
# `CLIPTextTransformer._build_causal_attention_mask` was removed in newer transformers.
# Matches original CLIP causal upper-triangular additive mask `[bsz, 1, seq_len, seq_len]`.
def _build_causal_attention_mask(bsz: int, seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Lazily creates causal attention mask with finfo(dtype).min above diagonal."""
    mask = torch.empty(bsz, seq_len, seq_len, dtype=dtype, device=device)
    mask.fill_(torch.finfo(dtype).min)
    mask.triu_(1)  # zero out the lower diagonal
    return mask.unsqueeze(1)  # expand attention_mask to [bsz, 1, seq_len, seq_len]


from pengi import get_audio_encoder
from pengi import Projection


######################################################################################
#  Audio Encoder
######################################################################################
class AudioEncoder(nn.Module):
    def __init__(self, audioenc_name:str, d_in: int, d_out: int, sample_rate: int, window_size: int,
            hop_size: int, mel_bins: int, fmin: int, fmax: int, classes_num: int, 
            specaug: bool, mixup: bool, use_pretrained_audioencoder: bool, freeze_audio_encoder_weights: bool,
            use_precomputed_melspec: bool, pretrained_audioencoder_path: str) -> None:
        super().__init__()

        audio_encoder, pretrained_emb_size = get_audio_encoder(audioenc_name)

        if use_pretrained_audioencoder:
            classes_num = 527
            d_in = pretrained_emb_size

        self.base = audio_encoder(
            sample_rate, window_size,
            hop_size, mel_bins, fmin, fmax,
            classes_num, d_in,
            specaug, mixup, use_precomputed_melspec)

        self.projection = Projection(pretrained_emb_size if use_pretrained_audioencoder else d_in, d_out)

        if freeze_audio_encoder_weights:
            for p in self.base.parameters():
                p.requires_grad = False

    def forward(self, x):
        out_dict = self.base(x)
        audio_features, audio_classification_output = out_dict['embedding'], out_dict['clipwise_output']
        projected_vec = self.projection(audio_features)
        return projected_vec, audio_classification_output



######################################################################################
#  Text Encoder
######################################################################################
class TextEncoder(nn.Module):
    def __init__(self, d_out: int, text_model: str, transformer_embed_dim: int, freeze_text_encoder_weights: bool) -> None:
        super().__init__()

        self.text_model = text_model
        # [COMPAT PATCH #3 - transformers >= 4.36]
        # Prefer eager attention for CLIP text encoder so explicit 4D causal + padding
        # additive masks behave identically to transformers==4.28.1 (avoids SDPA mask quirks).
        if 'clip' in text_model:
            try:
                self.base = AutoModel.from_pretrained(text_model, attn_implementation="eager")
            except TypeError:
                self.base = AutoModel.from_pretrained(text_model)
        else:
            self.base = AutoModel.from_pretrained(text_model)

        if 'clip' in text_model:
            self.clip_text_projection = self.base.text_projection
            self.base = self.base.text_model
            if 'base' in text_model:
                transformer_embed_dim = 512
        
        self.projection = Projection(transformer_embed_dim, d_out)

        if freeze_text_encoder_weights:
            for p in self.base.parameters():
                p.requires_grad = False


    def base_forward_overriden(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, BaseModelOutputWithPooling]:

        
        output_attentions = output_attentions if output_attentions is not None else self.base.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.base.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.base.config.use_return_dict

        if inputs_embeds is None:
            raise ValueError("You have to specify inputs_embeds")

        bsz, seq_len = inputs_embeds.shape[:2]

        if position_ids is None:
            if hasattr(self.base.embeddings, "position_ids"):
                position_ids = self.base.embeddings.position_ids[:, :seq_len].to(inputs_embeds.device)
            else:
                position_ids = torch.arange(seq_len, dtype=torch.long, device=inputs_embeds.device).unsqueeze(0)

        hidden_states = inputs_embeds + self.base.embeddings.position_embedding(position_ids)
        
        
        # CLIP's text model uses causal mask, prepare it here.
        # https://github.com/openai/CLIP/blob/cfcffb90e69f37bf2ff1e988237a0fbe41f33c04/clip/model.py#L324
        # [COMPAT PATCH #2] Use fallback `_build_causal_attention_mask` when removed in modern transformers.
        if hasattr(self.base, "_build_causal_attention_mask"):
            causal_attention_mask = self.base._build_causal_attention_mask(
                bsz, seq_len, hidden_states.dtype
            ).to(hidden_states.device)
        else:
            causal_attention_mask = _build_causal_attention_mask(
                bsz, seq_len, hidden_states.dtype, hidden_states.device
            )
        # expand attention_mask
        if attention_mask is not None:
            # [bsz, seq_len] -> [bsz, 1, tgt_seq_len, src_seq_len]
            attention_mask = _expand_mask(attention_mask, hidden_states.dtype).to(hidden_states.device)

        # [COMPAT PATCH #4 - transformers 4.28 through 5.x]
        # Inspect encoder.forward signature so both separate `causal_attention_mask`
        # and merged 4D `attention_mask` APIs work seamlessly.
        encoder_params = inspect.signature(self.base.encoder.forward).parameters
        encoder_kwargs = {"inputs_embeds": hidden_states}
        if "causal_attention_mask" in encoder_params:
            encoder_kwargs["attention_mask"] = attention_mask
            encoder_kwargs["causal_attention_mask"] = causal_attention_mask
        else:
            if attention_mask is not None:
                combined_mask = (causal_attention_mask + attention_mask).clamp(
                    min=torch.finfo(hidden_states.dtype).min
                )
            else:
                combined_mask = causal_attention_mask
            encoder_kwargs["attention_mask"] = combined_mask
        if "output_attentions" in encoder_params:
            encoder_kwargs["output_attentions"] = output_attentions
        if "output_hidden_states" in encoder_params:
            encoder_kwargs["output_hidden_states"] = output_hidden_states
        if "return_dict" in encoder_params:
            encoder_kwargs["return_dict"] = return_dict

        encoder_outputs = self.base.encoder(**encoder_kwargs)

        last_hidden_state = (
            encoder_outputs.last_hidden_state
            if hasattr(encoder_outputs, "last_hidden_state")
            else encoder_outputs[0]
        )
        last_hidden_state = self.base.final_layer_norm(last_hidden_state)

        # text_embeds.shape = [batch_size, sequence_length, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        # casting to torch.int for onnx compatibility: argmax doesn't support int64 inputs with opset 14
        pooled_output = last_hidden_state[
            torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device),
            input_ids.to(dtype=torch.int, device=last_hidden_state.device).argmax(dim=-1),
        ]
        
        if not return_dict:
            if isinstance(encoder_outputs, tuple):
                return (last_hidden_state, pooled_output) + encoder_outputs[1:]
            extras = tuple(
                v for v in (
                    getattr(encoder_outputs, "hidden_states", None),
                    getattr(encoder_outputs, "attentions", None),
                ) if v is not None
            )
            return (last_hidden_state, pooled_output) + extras

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=getattr(encoder_outputs, "hidden_states", None),
            attentions=getattr(encoder_outputs, "attentions", None),
        )

    def forward(self, x):
        if 'clip' in self.text_model:
            pooled_output = self.base_forward_overriden(**x)[1] # get pooled output
            out = self.clip_text_projection(pooled_output)  # get CLS token output
        else:
            out = self.base(**x)[0]
            out = out[:, 0, :]  # get CLS token output
        
        projected_vec = self.projection(out)
        return projected_vec
