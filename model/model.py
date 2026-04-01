from transformers import PretrainedConfig


class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


import torch
import math
import torch.nn as nn
from torch.nn import init
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from torch.nn import functional as F
from .activation_functions import ACT2FN

#继承nn.Module
class RMSNorm(nn.modules):
#_init_初始化
    def __init__(self,dim:int,eps:float=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
#_norm
    def _norm(self,x):
        return torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)*x

#forword
    def forward(self,x):
        return self.weight*self._norm(x.float()).type_as(x)
def precompute_freq_cis(
        dim:int,
        end:int = int(32*1024),
        rope_base:float = 1e6,
        rope_scaling:Optional[dict]=None
):
    #1.初始化RoPE
    freqs,atten_factors=(1.0/(rope_base**(torch.range(0,dim,2)[:(dim//2)].float()/dim)),1.0)
    if rope_scaling is not None:
        2.#从配置字典中提取Yarn的超参数
        #originmax:最长文本长度,如2048,4096等
        #factor:要扩展的倍数,比如将2k扩展到32k那么factor就是16
        #beta_fast:波长大于此边界的不进行缩放
        #beta_slow:波长小于此边界的进行全量缩放
        #atten_factor:注意力温度补偿,防止距离拉长导致的注意力分散
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )
        #只有当推理长度大于训练长度时才应用缩放
        if end/orig_max>1:
            #3.通过波长比例b得到缩放分界点索引inv_dim的函数映射
            inv_dim=lambda b:(dim*math.log(orig_max/(rope_base*2*math.pi)))/(2*math.log(rope_base))
            #4.计算高频区域和低频区域的分界点
            #low:不需要缩放的高频区域的索引
            #high:需要完全缩放的低频区域的索引
            low,high=(
                max(math.floor(inv_dim(beta_fast)),0),
                min(math.ceil(inv_dim(beta_slow)),dim//2-1),
            )
            #5.计算缩放因子
            #low之前,ramp为0,high之后,ramp为1在low和high之间,先行过度
            ramp = torch.clamp(
                (torch.arange(dim // 2,device=freqs.device).float() - low)/max(high - low, 0.001),
                min = 0,
                max = 1,
            )
            #当 ramp =0的时候(高频);系数为1,保持原频率
            #当ramp=1的时候(低频):系数为1/factor,即对频率进行线性插值缩放
            #ramp在0和1之间的时候,过度处理
            freqs=freqs*(1-ramp+ramp/factor)
        #根据end,生成位置索引t
        t=torch.arange(end, device=freqs.device).float()

        #计算外积,将t和频率部分相乘,得到每个位置的旋转角度
        freqs = torch.outer(t, freqs).float()

        #计算sin和cosin,并应用注意力补偿
        freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)],dim = -1) *atten_factors
        freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)],dim = -1) *atten_factors

        return freqs_cos,freqs_sin
#编写rope
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    #将[a,b]调整为[-b,a]
    #-x[..., x.shape[-1] // 2 :]取出x的后半部分取负值
    #x[...,:x.shape[-1] // 2]
    def rotate_half(x):
        return torch.cat(
            (-x[..., x.shape[-1] // 2 :],x[..., : x.shape[-1] // 2]),dim=-1
        )
    #x_rotate = 
    q_embed = (q*cos.unsqueeze(unsqueeze_dim)+(rotate_half(q)*sin.unsqueeze(unsqueeze_dim)))
    k_embed = (k*cos.unsqueeze(unsqueeze_dim)+(rotate_half(k)*sin.unsqueeze(unsqueeze_dim)))
    return q_embed,k_embed
def repeat_kv(x:torch.Tensor,n_rep:int)->torch.Tensor:
    bs,slen,num_key_value_heas,head_dim=x.shape
    if n_rep ==1:
        return x
    return(
        x[:,:,:,None,:]
        .expend(bs,slen,num_key_value_heas,n_rep,head_dim)
        .reshape(bs,slen,num_key_value_heas*n_rep,head_dim)
    )
class Attention(nn.module):
    def __init__(self,args:MokioMindConfig):
        self.num_key_value_head=args.num_key_value_heads if args.num_key_value_heads is None else args.num_attention_heads

        assert args.num_attention_heads % self.num_key_value_head == 0, (
        "num_attention_heads must be divisible by num_key_val_heads")

        self.n_local_heads = args.num_attention_heads
        self.num_key_value_head = args.num_key_value_heads
        self.n_rep = self.n_local_heads/self.num_key_value_head
        self.head_dim = args.hidden_size//args.num_attention_heads

        self.q_proj = nn.linear(args.hidden_size, args.num_attention_heads*self.head_dim,bias=False)
        self.k_proj = nn.linear(args.hidden_size, args.num_key_value_heads*self.head_dim,bias=False)
        self.v_proj = nn.linear(args.hidden_size, args.num_key_value_heads*self.head_dim,bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads*self.head_dim,args.hidden_size,bias=False)

        # Dropout层用于正则化
        self.attn_dropout = nn.Dropout(args.dropout)    # 注意力权重dropout
        self.resid_dropout = nn.Dropout(args.dropout)   # 残差连接dropout
        self.dropout = args.dropout                      # 保存dropout率
        
        self.flash=hasattr(torch.nn.functional,'scaled_dot_product_attention') and args.flash_attention

        #投影，计算qkv
        #将输入拆分为多个头，用view实现
        #对于q和k使用rope
        #对于k和v，使用repeat，注意kvcache
        #进行attention计算
        
        def forward(
                self,
                x:torch.Tensor,
                position_embedding:Tuple[torch.Tensor,torch.Tensor],
                past_key_value:Optional[Tuple[torch.Tensor,torch.Tensor]]=None,
                use_cache=False,
                attention_mask:Optional[torch.Tensor]=None,
                ) -> torch.Tensor:
            #投影，计算akv
            bsz, seq_len, _ = x.shape
            xq,xk,xv = self.q_proj(x),self.k_proj(x),self.v_proj(x)#[bsz, seq_len, num_attention_heads*head_dim] [bsz, seq_len, num_key_value_heads*head_dim] [bsz, seq_len, num_key_value_heads*head_dim]
            #拆分为多个头
            q = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
            k = xk.view(bsz, seq_len, self.num_key_value_head, self.head_dim)
            v = xv.view(bsz, seq_len, self.num_key_value_head, self.head_dim)

            #对于q和k应用RoPE
            cos, sin = position_embedding
            xq,xk = apply_rotary_pos_emb(q, k, cos[:seq_len], sin[:seq_len])
            
            #对于k和v，使用repeat_kv进行重复
            if past_key_value is not None:
                xk = torch.cat([past_key_value[0], xk], dim=1)
                xv = torch.cat([past_key_value[1], xv], dim=1)
            past_key_value = (xk, xv) if use_cache else None

            xq,xk,xv = (
                xq.transpose(1,2),
                #[bsz, n_local_heads, seq_len, head_dim]
                repeat_kv(xk, self.n_rep).transpose(1,2),
                repeat_kv(xv, self.n_rep).transpose(1,2)
            )
            #进行attention计算
            if self.flash and seq_len>1 and (attention_mask is None or torch.all(attention_mask==1)):
                attn_mask=(None 
                           if attention_mask is None 
                           else attention_mask.view(bsz,1,1,-1).
                           expand(bsz,self.n_local_heads,seq_len,-1).bool()
                )
                output =F.scaled_dot_product_attention(xq,xk,xv,attention_mask=attn_mask,
                                                       dropout_p=self.dropout if self.training else 0.0,
                                                       is_causal=True)
            else:
                #手动实现attention,这里实现的是掩码机制,将右上角的掩码设置为-inf,保证每个位置只能关注到之前的位置,在softmax的时候被掩盖的位置概率为0
                scores = (xq@xk.transpose(-2,-1))/math.sqrt(self.head_dim)
                #[bsz, n_local_heads, seq_len, seq_len]
                scores=scores+torch.triu(
                    torch.full((seq_len,seq_len),float("-inf"),device=scores.device),
                    diagonal=1
                ).unsqueeze(0).unsqueeze(0)

                #最后拼接
                if attention_mask is not None:
                    extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                    #[bsz, 1, 1, seq_len]
                    extended_attention_mask = (1.0 - extended_attention_mask) * -1e9
                    scores = scores + extended_attention_mask

                scores = F.softmax(scores.float(),dim=-1).type_as(xq)
                scores = self.attn_dropout(scores)
                output = scores @ xv
                #[bsz, n_local_heads, seq_len, head_dim]
            output = output.transpose(1,2).reshape(bsz,seq_len,-1)
            #[bsz, seq_len, n_local_heads*head_dim]
            output = self.resid_dropout(self.o_proj(output))
            #[bsz, seq_len, hidden_size]
            return output,past_key_value

class FeedForward(nn.Module):
    #初始化
    #升维
    #降维
    #门控
    #dropout
    #激活函数
    def __init__(self,args:MokioMindConfig):
        #1.初始化
        super().__init__()
        #2.升维
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size/8*3)
            args.intermediate_size = 64*((intermediate_size+64-1)//64)
        
        self.up_proj = nn.Linear(args.hidden_size,args.intermediate_size,bias=False)
        self.down_proj = nn.Linear(args.intermediate_size,args.hidden_size,bias=False)
        self.gate_proj = nn.Linear(args.hidden_size,args.intermediate_size,bias=False)
        self.dropout = nn.Dropout(args.dropout)
        self.act_fn = ACT2FN[args.hidden_act]
    def forward(self,x):
        return self.dropout(
            self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
            )


class MokioMindBlock(nn.Module):
    def __init__(self,layer_id:int,config:MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size//self.num_attention_heads
        self.self_attn = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm  = RMSNorm(self.hidden_size,eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(self.hidden_size,eps=config.rms_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self,
                hidden_states:torch.Tensor,
                position_embedding,past_key_value=None,
                use_cache=False,
                attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(self.input_layernorm(hidden_states),
                                                          position_embedding,
                                                          past_key_value,use_cache,
                                                          attention_mask
                                                          )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states+self.mlp(
            self.post_attention_layernorm(hidden_states))
        
        return hidden_states,present_key_value
class MokioMindModel(nn.Module):
    def __init__(self,config:MokioMindConfig):
        super().__init__()
        self.vocab_size, self.hidden_size = config.vocab_size, config.hidden_size
        #
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        
        self.layers = nn.ModuleList(
            [MokioMindBlock(i,config) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
        
        #rope预计算
        freqs_cos, freqs_sin = precompute_freq_cis(
            dim=config.hideden_size // config.num_attention_heads,
            end = config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
            )
        
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)
    
    def forward(
            self,
            input_ids:torch.Tensor,
            attention_mask:Optional[torch.Tensor]=None,
            past_key_values:Optional[Tuple[torch.Tensor]]=None,
            use_cache:Optional[bool]=False,
            **kwargs,
    ):
        batch_size, seq_len = input_ids.shape

        if hasattr(past_key_values, 'shape'):
            past_key_values = None
        past_key_values = past_key_values or [None]*len(self.layers)

        start_pos = (
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )

        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embedding = (
            self.freqs_cos[start_pos : start_pos + seq_len], 
            self.freqs_sin[start_pos : start_pos + seq_len]
            )
        
        presents =[]

        for layer_idx,(layer,past_key_values) in enumerate(
            zip(self.layers,past_key_values)
        ):
            hidden_states,present = layer(
                hidden_states,
                position_embedding,
                past_key_value=past_key_values,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )

            presents.append(present)
        
        hidden_states = self.norm(hidden_states)

        return hidden_states, present

class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig

    def __init__(self, config: MokioMindConfig):
        super().__int__(config)
        self.config = config
        self.model = MokioMindModel(config)
        self.lm.head = nn.Linear(
            self.config.hidden_size,self.config.vocab_size,bias=False
        )

        #权重共享
        #输出层的权重和嵌入层的权重共享
        self.model.embed_tokens.weight = self.lm_head.weight

        self.OUT = CausalLMOutputWithPast()

    def forward(
            self,
            input_ids:Optional[torch.Tensor]=None,
            attention_mask:Optional[torch.Tensor]=None,
            past_key_values:Optional[Tuple[torch.Tensor]]=None,
            use_cache:Optional[bool]=False,
            logits_to_keep:Union[int, torch.Tensor]=0,
            **args
    ):
        hidden_states, past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args
        )
        #logits_to_keep是整数，就保留最后n个位置
        #生成的时候只需要最后的logits来预测下一个token

        slice_indices = (
            slice(-logits_to_keep, None) 
            if isinstance(logits_to_keep, int) 
            else logits_to_keep
        )

        logits = self.lm_head(hidden_states[:, slice_indices, :])
        
        self.OUT.__setitem__("last_hidden_state", hidden_states)
        self.OUT.__setitem__("logits", logits)
        self.OUT.__setitem__("past_key_values", past_key_values)

        return self.OUT