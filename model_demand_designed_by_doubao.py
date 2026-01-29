import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_score(score, mode='minmax'):
    # score: (B,3) 值域一般 1-5
    if mode == 'minmax':
        return (score - 1.0) / 4.0  # 变成 [0,1]
    elif mode == 'zscore':
        mean = score.mean(dim=0, keepdim=True)
        std = score.std(dim=0, keepdim=True).clamp(min=1e-6)
        return (score - mean) / std
    else:
        return score

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim)
        )
    def forward(self,x): return self.net(x)

def nt_xent_loss(z_i, z_j, temperature=0.1):
    # z_i, z_j: (B, D) normalized embeddings
    z_i = F.normalize(z_i, dim=1)
    z_j = F.normalize(z_j, dim=1)
    representations = torch.cat([z_i, z_j], dim=0)  # (2B, D)
    similarity_matrix = torch.matmul(representations, representations.T)  # (2B,2B)
    # mask out self
    batch_size = z_i.size(0)
    labels = torch.arange(batch_size).cuda() if z_i.is_cuda else torch.arange(batch_size)
    labels = torch.cat([labels, labels], dim=0)
    mask = (~torch.eye(2*batch_size, 2*batch_size, dtype=torch.bool)).to(similarity_matrix.device)
    sim = similarity_matrix / temperature
    sim_exp = torch.exp(sim) * mask
    # positive similarities: i with i+B and vice versa
    positives = torch.exp(torch.sum(z_i * z_j, dim=-1) / temperature)
    positives = torch.cat([positives, positives], dim=0)
    denom = sim_exp.sum(dim=1)
    loss = -torch.log(positives / denom)
    return loss.mean()


class DemandEnhancedPopPred_V0(nn.Module):
    def __init__(self, visual_dim=768, textual_dim=768, demand_dim=768, hidden_dim=512, output_dim=1, user_dim = 8):
        super().__init__()
        self.visual_dim = visual_dim
        self.textual_dim = textual_dim
        self.demand_dim = demand_dim

        # -------- 模块定义 --------
        self.visual_demand_fusion = nn.Sequential(
            nn.LayerNorm(visual_dim + demand_dim * 3),
            nn.Linear(visual_dim + demand_dim * 3, visual_dim),
            nn.GELU(),
            nn.LayerNorm(visual_dim)
        )

        self.text_demand_fusion = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(textual_dim + demand_dim),
                nn.Linear(textual_dim + demand_dim, textual_dim),
                nn.GELU(),
                nn.LayerNorm(textual_dim)
            ) for _ in range(3)
        ])

        self.visual_demand_cat = nn.Sequential(
            nn.LayerNorm((visual_dim + textual_dim) + demand_dim),
            nn.Linear((visual_dim + textual_dim) + demand_dim, 1),
            nn.Sigmoid()
        )

        # score 映射
        self.score_proj = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, demand_dim),
            nn.GELU()
        )
        

        # fusion gate
        self.fusion_gate = nn.Sequential(
            nn.LayerNorm(visual_dim + textual_dim * 3 + demand_dim * 3 + demand_dim),
            nn.Linear(visual_dim + textual_dim * 3 + demand_dim * 3 + demand_dim, 7),
            nn.Softmax(dim=1)
        )

        # 预测头
        self.predict_head = nn.Sequential(
            nn.LayerNorm(visual_dim + textual_dim * 3 + demand_dim * 3 + demand_dim),
            nn.Linear(visual_dim + textual_dim * 3 + demand_dim * 3 + demand_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        textual_feature = textual_feature.squeeze() 
        visual_feature = visual_feature.squeeze()


        demand_features = [prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding]

        # ---------- Step 1: 模态内需求对齐 ----------
        visual_demand_cat = torch.cat([visual_feature] + demand_features, dim=-1)
        aligned_visual = self.visual_demand_fusion(visual_demand_cat)  # (B,768)

        aligned_texts = []
        for i, d in enumerate(demand_features):
            text_demand_cat = torch.cat([textual_feature, d], dim=-1)
            aligned_text = self.text_demand_fusion[i](text_demand_cat)
            aligned_texts.append(aligned_text)

        # 拼接3个文本对齐特征
        aligned_texts_flat = torch.cat(aligned_texts, dim=-1)  # (B, 2304)

        # ---------- Step 3: 融合 ----------
        fused_features = torch.cat([
            aligned_visual,
            aligned_texts_flat,
        ], dim=-1)  # (B, 5376 + 768 = 6144)

        fusion_weights = self.fusion_gate(fused_features)  # (B,7)

        # 各个子特征段（7个）
        parts = [
            aligned_visual,
            aligned_texts[0],
            aligned_texts[1],
            aligned_texts[2],
        ]

        # 拼接7个特征（B,5376）
        fused_cat = torch.cat(parts, dim=-1)

        # 扩展权重到维度
        expanded_weights = []
        for i in range(7):
            expanded_weights.append(fusion_weights[:, i:i+1].expand(-1, 768))
        all_weights = torch.cat(expanded_weights, dim=-1)  # (B,5376)

        weighted = fused_cat * all_weights

        # ---------- Step 4: 预测 ----------
        predictor_input = torch.cat([weighted], dim=-1)  # (B,6144)
        pop_pred = self.predict_head(predictor_input)  # (B,1)

        return pop_pred
    

class DemandEnhancedPopPred_MultiContrast(nn.Module):
    def __init__(self, visual_dim=768, textual_dim=768, demand_dim=768, hidden_dim=512, proj_dim=256):
        super().__init__()
        # reuse simpler fusion: concat aligned_visual + aligned_texts_flat + demand concat
        self.visual_demand_fusion = nn.Sequential(
            nn.LayerNorm(visual_dim + demand_dim * 3),
            nn.Linear(visual_dim + demand_dim * 3, visual_dim),
            nn.GELU()
        )
        self.text_demand_fusion = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(textual_dim + demand_dim), nn.Linear(textual_dim + demand_dim, textual_dim), nn.GELU())
            for _ in range(3)
        ])
        # final encoder for content
        self.content_encoder = nn.Sequential(nn.LayerNorm(visual_dim + textual_dim*3 + demand_dim*3),
                                             nn.Linear(visual_dim + textual_dim*3 + demand_dim*3, hidden_dim),
                                             nn.GELU())

        self.predict_head = nn.Linear(hidden_dim, 1)
        self.score_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 3))  # predict normalized score

        # projection heads for contrastive
        self.proj_content = ProjectionHead(hidden_dim, out_dim=proj_dim)
        self.proj_demand = ProjectionHead(demand_dim, out_dim=proj_dim)

    def forward(self, visual_feature, textual_feature, score,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        demand_features = [prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding]
        visual_demand_cat = torch.cat([visual_feature] + demand_features, dim=-1)
        aligned_visual = self.visual_demand_fusion(visual_demand_cat)
        aligned_texts = []
        for i, d in enumerate(demand_features):
            aligned_texts.append(self.text_demand_fusion[i](torch.cat([textual_feature, d], dim=-1)))
        aligned_texts_flat = torch.cat(aligned_texts, dim=-1)

        fused = torch.cat([aligned_visual, aligned_texts_flat, torch.cat(demand_features, dim=-1)], dim=-1)
        content_repr = self.content_encoder(fused)  # (B, hidden_dim)

        pop_pred = self.predict_head(content_repr)
        score_pred = self.score_head(content_repr)  # auxiliary

        # proj for contrastive: content_proj vs each demand embedding (we average demands)
        content_proj = self.proj_content(content_repr)  # (B,proj_dim)
        # create a per-sample demand anchor: mean of demand embeddings (or could be weighted by score)
        demand_anchor = (prac_feature_embedding + intere_feature_embedding + wonder_feature_embedding) / 3.0
        demand_proj = self.proj_demand(demand_anchor)  # (B, proj_dim)

        return pop_pred, score_pred, content_proj, demand_proj


class DemandEnhancedPopPred_ScoreGate(nn.Module):
    def __init__(self, visual_dim=768, textual_dim=768, demand_dim=768, hidden_dim=512, nhead=8):
        super().__init__()
        D = visual_dim
        self.visual_proj = nn.Linear(visual_dim, D)
        self.text_proj = nn.Linear(textual_dim, D)
        self.demand_proj = nn.Linear(demand_dim, D)
        # project score to token embedding
        self.score_token_proj = nn.Linear(3, D)
        # transformer encoder to fuse tokens
        encoder_layer = nn.TransformerEncoderLayer(d_model=D, nhead=nhead, dim_feedforward=2048, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.readout = nn.Sequential(nn.LayerNorm(D*5), nn.Linear(D*5, hidden_dim), nn.GELU(), nn.Linear(hidden_dim,1))

    def forward(self, visual_feature, textual_feature, score,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        # project to common dim
        v = self.visual_proj(visual_feature)    # (B,D)
        t = self.text_proj(textual_feature)
        p = self.demand_proj(prac_feature_embedding)
        i = self.demand_proj(intere_feature_embedding)
        w = self.demand_proj(wonder_feature_embedding)
        s_tok = self.score_token_proj(normalize_score(score, mode='minmax'))  # (B,D)

        # build tokens: (seq_len=6, B, D) for transformer
        tokens = torch.stack([v, t, p, i, w, s_tok], dim=0)
        # transformer expects (S,B,D)
        fused = self.transformer(tokens)  # (S,B,D)
        # readout: concat demand tokens + visual + text
        fused_cat = torch.cat([fused[0], fused[1], fused[2], fused[3], fused[4]], dim=-1)  # (B, D*5)
        out = self.readout(fused_cat)
        return out
    



class ScoreGatedAttentionPopPred(nn.Module):
    """
    Score-Gated Attention model.

    Inputs:
        visual_feature: (B, visual_dim)   -- e.g. ViT CLS (768)
        textual_feature: (B, textual_dim) -- e.g. BERT CLS (768)
        score: (B, 3)                     -- LLM 3-dim scores (1-5)
        prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding:
            (B, demand_dim) each -- LLM-provided embeddings for 3 demand types (768)

    Outputs:
        dict with keys:
            "pop_pred": (B,1)           -- predicted popularity (main)
            "score_pred": (B,3)         -- optional reconstruct of score (aux)
            "token_repr": (B, D)        -- pooled token repr (useful for analysis)
    """
    def __init__(self,
                 visual_dim=768,
                 textual_dim=768,
                 demand_dim=768,
                 d_model=768,        # transformer hidden dim (keep same for simplicity)
                 nhead=8,
                 num_encoder_layers=2,
                 ff_dim=2048,
                 dropout=0.1,
                 hidden_pred=512,
                 aux_score_head=True):
        super().__init__()
        # projections -> common embedding space (d_model)
        self.v_proj = nn.Linear(visual_dim, d_model)
        self.t_proj = nn.Linear(textual_dim, d_model)
        self.d_proj = nn.Linear(demand_dim, d_model)

        # score projections:
        # 1) score token (so transformer can read bias/context)
        self.score_token_proj = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, d_model),
            nn.GELU()
        )
        # 2) gates: produce 3 gate scalars or vectors to modulate demand tokens
        #    gate_scalar: (B,3) -> we will expand to (B,1) and multiply demand tokens
        self.score_to_gates = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, 3),
            nn.Sigmoid()  # [0,1] gating
        )

        # transformer encoder to fuse tokens
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=ff_dim, activation='gelu', dropout=dropout,
                                                   batch_first=False)  # we will provide (S,B,D)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # readout and heads
        self.readout_norm = nn.LayerNorm(d_model * 5)  # we'll concat selected tokens
        self.readout = nn.Sequential(
            nn.Linear(d_model * 5, hidden_pred),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.pop_head = nn.Linear(hidden_pred, 1)

        self.aux_score_head = aux_score_head
        if aux_score_head:
            self.score_head = nn.Sequential(
                nn.LayerNorm(hidden_pred),
                nn.Linear(hidden_pred, 3)
            )

    def forward(self, visual_feature, textual_feature, score,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        """
        Returns dict: {"pop_pred": (B,1), "score_pred": (B,3) (if enabled), "token_repr": (B, d_model*5)}
        """
        B = visual_feature.shape[0]
        # normalize score
        score_norm = normalize_score(score, mode='minmax')  # (B,3)

        # project content tokens
        v_tok = self.v_proj(visual_feature)      # (B, D)
        t_tok = self.t_proj(textual_feature)     # (B, D)

        # project demand tokens
        p_tok = self.d_proj(prac_feature_embedding)   # (B, D)
        i_tok = self.d_proj(intere_feature_embedding) # (B, D)
        w_tok = self.d_proj(wonder_feature_embedding) # (B, D)

        # compute gates from score -> (B,3) in (0,1)
        gates = self.score_to_gates(score_norm)  # (B,3)
        # apply gates to each demand token (elementwise scalar scaling)
        p_tok = p_tok * gates[:, 0:1]
        i_tok = i_tok * gates[:, 1:2]
        w_tok = w_tok * gates[:, 2:3]

        # score token (gives transformer direct "preference context")
        s_tok = self.score_token_proj(score_norm)  # (B, D)

        # Build token sequence: order = [v_tok, t_tok, p_tok, i_tok, w_tok, s_tok]
        # transformer expects (S, B, D)
        tokens = torch.stack([v_tok, t_tok, p_tok, i_tok, w_tok, s_tok], dim=0)  # (6, B, D)

        # Optional: add small positional bias? Not necessary for CLS-like tokens

        # Transformer fusion
        fused = self.transformer(tokens)  # (6, B, D)

        # Choose what to read out:
        # - use v,t (content tokens), the fused demand tokens, and the score token:
        fused_v = fused[0]  # (B,D)
        fused_t = fused[1]  # (B,D)
        fused_p = fused[2]
        fused_i = fused[3]
        fused_w = fused[4]
        fused_s = fused[5]

        # Create a pooled representation: concat [v,t,mean(demands),score_token]
        demands_mean = (fused_p + fused_i + fused_w) / 3.0  # (B,D)
        # To give richer info, we also include difference between content and demands
        # but keep it simple: concat [v, t, demands_mean, fused_s, v - demands_mean]
        diff = fused_v - demands_mean

        pooled = torch.cat([fused_v, fused_t, demands_mean, fused_s, diff], dim=-1)  # (B, D*5)

        # readout -> predictor
        x = self.readout_norm(pooled)
        x = self.readout(x)  # (B, hidden_pred)
        pop_pred = self.pop_head(x)  # (B,1)

        out = {"pop_pred": pop_pred, "token_repr": pooled}
        if self.aux_score_head:
            score_pred = self.score_head(x)  # (B,3)
            out["score_pred"] = score_pred

        return out
    

class DemandInteraction(nn.Module):
    """显式建模需求间协同/冲突"""
    def __init__(self, dim=768, nhead=4, num_layers=1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=nhead, dim_feedforward=dim*2, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, demands):  # (3,B,D)
        return self.encoder(demands)

class GatedFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
        self.transform = nn.Linear(dim * 2, dim)
        
    def forward(self, main_feature, auxiliary_feature):
        # main_feature: 主要特征 (B,D)
        # auxiliary_feature: 辅助特征 (B,D)
        combined = torch.cat([main_feature, auxiliary_feature], dim=-1)
        gate_value = self.gate(combined)
        transformed = self.transform(combined)
        return main_feature + gate_value * transformed

class JustTransformer(nn.Module):
    def __init__(self, visual_dim=768, textual_dim=768, demand_dim=768,
                 hidden_dim=512, nhead=8, user_dim=11):
        super().__init__()
        D = 768

        # ----- 1️⃣ 基础投影 -----
        self.visual_proj = nn.Linear(visual_dim, D)
        self.text_proj = nn.Linear(textual_dim, D)
        self.user_proj = nn.Linear(user_dim, D)  # 新增：用户信息投影


        # ----- 4️⃣ 主 Transformer -----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D, nhead=nhead, dim_feedforward=2048, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # ----- 5️⃣ 预测头（现在是7个token）-----
        self.readout = nn.Sequential(
            nn.LayerNorm(D * 3), 
            nn.Linear(D * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        visual_feature = visual_feature.squeeze()
        textual_feature = textual_feature.squeeze()

        # project modalities
        v = self.visual_proj(visual_feature)          # (B, D)
        t = self.text_proj(textual_feature)           # (B, D)
        u = self.user_proj(user_info)                 # (B, D) ← 新增

        # ----- Step 2️⃣: 融合所有 tokens（现在7个）-----
        tokens = torch.stack([v, t, u], dim=0)  # (7, B, D)
        fused = self.transformer(tokens)  # (7, B, D)

        # ----- Step 3️⃣: 读出 -----
        fused_cat = torch.cat([
            fused[0], fused[1], fused[2]
        ], dim=-1)  # (B, 7*D)
        out = self.readout(fused_cat)
        return out
    


class SocialJustTransformer(nn.Module):
    def __init__(self, visual_dim=768, textual_dim=768, demand_dim=768,
                 hidden_dim=512, nhead=8, user_dim=11):
        super().__init__()
        D = 512

        self.demand_proj = nn.Linear(demand_dim, D)
        # self.user_proj = nn.Linear(user_dim, D)  # 新增：用户信息投影

        # ----- 4️⃣ 主 Transformer -----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D, nhead=nhead, dim_feedforward=2048, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)

        # ----- 5️⃣ 预测头（现在是7个token）-----
        self.readout = nn.Sequential(
            nn.LayerNorm(D * 3),  
            nn.Linear(D * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        

        # project modalities

        p = self.demand_proj(prac_feature_embedding)  # (B, D)
        i = self.demand_proj(intere_feature_embedding)# (B, D)
        w = self.demand_proj(wonder_feature_embedding)# (B, D)

        # s_tok = self.score_token_proj(normalize_score(score, mode='minmax'))  # (B, D)

        # ----- Step 1️⃣: 需求交互 -----
        # demands = torch.stack([p, i, w], dim=0)       # (3, B, D)
        # inter_demands = self.demand_interaction(demands)  # (3, B, D)
        # p, i, w = inter_demands[0], inter_demands[1], inter_demands[2]

        # ----- Step 2️⃣: 融合所有 tokens（现在7个）-----
        tokens = torch.stack([p, i, w], dim=0)  # (7, B, D)
        fused = self.transformer(tokens)  # (7, B, D)

        # ----- Step 3️⃣: 读出 -----
        fused_cat = torch.cat([
            fused[0], fused[1], fused[2]
        ], dim=-1)  # (B, 7*D)
        out = self.readout(fused_cat)
        return out




class OnlyUser(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.user_network  = nn.Sequential(
            nn.LayerNorm(11),
            nn.Linear(11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self,  user_info):
        return self.user_network(user_info)



    

class JustConcat(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.readout = nn.Sequential(
            nn.LayerNorm(6),
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        combined_content = torch.cat([visual_feature, textual_feature], dim=1)
        return self.readout(user_info)



class GatedModel(nn.Module):

# 普通训练
# nRMSE = 0.33224934339523315
# SRC = 0.7301498968991499
# MAE = 0.587269245646894
# MSE = 0.7334146099165082

# 渐进式训练
# nRMSE = 0.3540155291557312
# SRC = 0.7122913332860383
# MAE = 0.5760857770219445
# MSE = 0.779448595829308


    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        # 用户特征分支
        self.user_network  = nn.Sequential(
            nn.LayerNorm(11),
            nn.Linear(11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 内容特征分支
        self.content_network = nn.Sequential(
            nn.LayerNorm(768 * 2 + 11),
            nn.Linear(768 * 2 + 11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        # 1. 分别得到用户基线和内容贡献

        visual_feature = visual_feature.squeeze()
        textual_feature = textual_feature.squeeze()


        baseline_pred = self.user_network(user_info)

        combined_content = torch.cat([visual_feature, textual_feature, user_info], dim=1)
        content_contribution = self.content_network(combined_content)
        
        
        # 3. 加权融合：最终预测 = (1-权重)*基线 + 权重*内容贡献
        final_pred =  baseline_pred +  content_contribution
        
        return final_pred
    



class SocialGatedModel(nn.Module):

# 普通训练
# nRMSE = 0.3191773295402527
# SRC = 0.7120959669775405
# MAE = 0.571672186255455
# MSE = 0.7072178134694695

    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        # 用户特征分支
        self.user_network  = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 内容特征分支
        self.content_network = nn.Sequential(
            nn.LayerNorm(768 * 3 + 8),
            nn.Linear(768 * 3 + 8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        # 1. 分别得到用户基线和内容贡献
        baseline_pred = self.user_network(user_info)

        combined_content = torch.cat([prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, user_info], dim=1)
        content_contribution = self.content_network(combined_content)
        
        
        # 3. 加权融合：最终预测 = (1-权重)*基线 + 权重*内容贡献
        final_pred =  baseline_pred +  content_contribution
        
        return final_pred
    


class ProgressiveGatedModel(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        # 用户特征分支
        self.user_network = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 内容特征分支
        self.content_network = nn.Sequential(
            nn.LayerNorm(768 * 2),
            nn.Linear(768 * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 门控网络
        self.gate_network = nn.Sequential(
            nn.LayerNorm(8 + 768 * 2),
            nn.Linear(8 + 768 * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 渐进训练参数
        self.progressive_alpha = nn.Parameter(torch.tensor(0.0))  # 从0开始学习
        self.freeze_content = True  # 初始冻结内容网络

    def unfreeze_content_network(self):
        """解冻内容网络，开始渐进训练"""
        print("解冻内容网络，开始渐进训练...")
        for param in self.content_network.parameters():
            param.requires_grad = True
        for param in self.gate_network.parameters():
            param.requires_grad = True
        self.freeze_content = False

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        baseline_pred = self.user_network(user_info)
        
        # 如果内容网络被冻结，直接返回用户基线
        if self.freeze_content:
            return baseline_pred
        
        # 渐进式融合
        combined_content = torch.cat([visual_feature, textual_feature], dim=1)
        content_contribution = self.content_network(combined_content)
        
        gate_input = torch.cat([user_info, visual_feature, textual_feature], dim=1)
        content_weight = self.gate_network(gate_input)
        
        # 使用渐进alpha控制内容权重的影响
        progressive_weight = torch.sigmoid(self.progressive_alpha) * content_weight
        
        final_pred = (1 - progressive_weight) * baseline_pred + progressive_weight * content_contribution
        
        return final_pred
    



class CBAN(nn.Module):

    def __init__(self, feature_dim=768):
        super(CBAN, self).__init__()

        self.feature_dim = feature_dim

        self.visual_embedding = nn.Linear(feature_dim, feature_dim)

        self.textual_embedding = nn.Linear(feature_dim, feature_dim)

        self.tahn = nn.Tanh()

        self.dual_attention_linear_1 = nn.Linear(feature_dim * 2, feature_dim)

        self.dual_attention_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        self.cross_modal_linear_1 = nn.Linear(feature_dim * 2, feature_dim)

        self.cross_modal_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        self.uni_modal_linear_1 = nn.Linear(feature_dim, 1)

        self.uni_modal_linear_2 = nn.Linear(feature_dim, 1)

        self.predict_linear = nn.Linear(feature_dim * 2, 1)

        self.add_attention_linear_1 = nn.Linear(feature_dim, 1)

        self.add_attention_linear_2 = nn.Linear(feature_dim, 1)

        self.add_attention_linear_3 = nn.Linear(feature_dim, 1)

        self.add_attention_matrix_1 = nn.Parameter(torch.randn(1, feature_dim))

        self.add_attention_matrix_2 = nn.Parameter(torch.randn(1, feature_dim))

    def forward(self, visual_feature, textual_feature):
        # textual_feature = textual_feature.unsqueeze(1) #64 1 768
        # visual_feature = visual_feature.unsqueeze(1)# 64 1 768

        # print('shape of visual_feature:', visual_feature.shape)
        # print('shape of textual_feature:', textual_feature.shape)

        visual_feature_emb = self.visual_embedding(visual_feature)

        visual_feature_emb = self.tahn(visual_feature_emb)

        textual_feature_emb = self.textual_embedding(textual_feature)

        textual_feature_emb = self.tahn(textual_feature_emb)

        S = self.tahn(self.add_attention_linear_1(visual_feature_emb + textual_feature_emb))

        T_p = torch.matmul(torch.softmax(S, dim=1), textual_feature) 

        V_p = torch.matmul(torch.softmax(S.transpose(1, 2), dim=1), visual_feature)

        T_n = torch.matmul(-1 * torch.softmax(S, dim=1), textual_feature)

        V_n = torch.matmul(-1 * torch.softmax(S.transpose(1, 2), dim=1), visual_feature)

        T_star = self.dual_attention_linear_1(torch.cat([T_p, T_n], dim=2))

        V_star = self.dual_attention_linear_2(torch.cat([V_p, V_n], dim=2))

        T_star = self.tahn(T_star)

        V_star = self.tahn(V_star)

        V_f = self.cross_modal_linear_1(torch.cat([visual_feature, T_star], dim=2))

        T_f = self.cross_modal_linear_2(torch.cat([textual_feature, V_star], dim=2))

        V_f = self.tahn(V_f)

        T_f = self.tahn(T_f)

        alpha_v = self.tahn(self.add_attention_linear_2(V_f + self.add_attention_matrix_1))

        # print('shape of alpha_v:', alpha_v.shape)
        # print('shape of V_f:', V_f.shape)

        V_f_star = torch.matmul(alpha_v.transpose(1, 2), V_f)

        alpha_t = self.tahn(self.add_attention_linear_3(T_f + self.add_attention_matrix_2))

        T_f_star = torch.matmul(alpha_t.transpose(1, 2), T_f)

        output = self.predict_linear(torch.cat([V_f_star, T_f_star], dim=2))

        output = output.squeeze(2)

        return output
    

class SocialCBAN(nn.Module):

    def __init__(self, feature_dim=768):
        super(CBAN, self).__init__()

        self.feature_dim = feature_dim

        self.visual_embedding = nn.Linear(feature_dim, feature_dim)

        self.textual_embedding = nn.Linear(feature_dim, feature_dim)

        self.tahn = nn.Tanh()

        self.dual_attention_linear_1 = nn.Linear(feature_dim * 2, feature_dim)

        self.dual_attention_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        self.cross_modal_linear_1 = nn.Linear(feature_dim * 2, feature_dim)

        self.cross_modal_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        self.uni_modal_linear_1 = nn.Linear(feature_dim, 1)

        self.uni_modal_linear_2 = nn.Linear(feature_dim, 1)

        self.predict_linear = nn.Linear(feature_dim * 2, 1)

        self.add_attention_linear_1 = nn.Linear(feature_dim, 1)

        self.add_attention_linear_2 = nn.Linear(feature_dim, 1)

        self.add_attention_linear_3 = nn.Linear(feature_dim, 1)

        self.add_attention_matrix_1 = nn.Parameter(torch.randn(1, feature_dim))

        self.add_attention_matrix_2 = nn.Parameter(torch.randn(1, feature_dim))

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):


        visual_feature_emb = self.visual_embedding(visual_feature)

        visual_feature_emb = self.tahn(visual_feature_emb)

        textual_feature_emb = self.textual_embedding(textual_feature)

        textual_feature_emb = self.tahn(textual_feature_emb)

        S = self.tahn(self.add_attention_linear_1(visual_feature_emb + textual_feature_emb))

        T_p = torch.matmul(torch.softmax(S, dim=1), textual_feature) 

        V_p = torch.matmul(torch.softmax(S.transpose(1, 2), dim=1), visual_feature)

        T_n = torch.matmul(-1 * torch.softmax(S, dim=1), textual_feature)

        V_n = torch.matmul(-1 * torch.softmax(S.transpose(1, 2), dim=1), visual_feature)

        T_star = self.dual_attention_linear_1(torch.cat([T_p, T_n], dim=2))

        V_star = self.dual_attention_linear_2(torch.cat([V_p, V_n], dim=2))

        T_star = self.tahn(T_star)

        V_star = self.tahn(V_star)

        V_f = self.cross_modal_linear_1(torch.cat([visual_feature, T_star], dim=2))

        T_f = self.cross_modal_linear_2(torch.cat([textual_feature, V_star], dim=2))

        V_f = self.tahn(V_f)

        T_f = self.tahn(T_f)

        alpha_v = self.tahn(self.add_attention_linear_2(V_f + self.add_attention_matrix_1))

        # print('shape of alpha_v:', alpha_v.shape)
        # print('shape of V_f:', V_f.shape)

        V_f_star = torch.matmul(alpha_v.transpose(1, 2), V_f)

        alpha_t = self.tahn(self.add_attention_linear_3(T_f + self.add_attention_matrix_2))

        T_f_star = torch.matmul(alpha_t.transpose(1, 2), T_f)

        output = self.predict_linear(torch.cat([V_f_star, T_f_star], dim=2))

        output = output.squeeze(2)

        return output


class ResCBAN(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.user_network  = OnlyUser(hidden_dim, dropout)
        self.content_network = CBAN()
        self.gate = nn.Linear(1, 1)  # gating parameter

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        content = self.content_network(visual_feature, textual_feature)
        user_base = self.user_network(user_info)
        
        gate = torch.sigmoid(self.gate(user_base))   # 用户调节内容影响

        final_pred = user_base + gate * content
        return final_pred
    




class UserEncoder(nn.Module):
    """Encode raw user features into a dense user embedding and a scalar baseline.
    - input: user_info tensor shape [B, user_dim]
    - outputs:
        * user_emb [B, feature_dim]
        * user_base [B, 1]   (a baseline prediction from user only)
        * user_gate_logits [B, 1] (used to gate content contribution)
    """
    def __init__(self, user_dim=11, feature_dim=768, hidden=128, dropout=0.2):
        super().__init__()
        self.norm = nn.LayerNorm(user_dim)
        self.net = nn.Sequential(
            nn.Linear(user_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feature_dim),
            nn.Tanh()
        )
        # small heads
        self.base_head = nn.Sequential(nn.Linear(user_dim, hidden//2), nn.GELU(), nn.Linear(hidden//2, 1))
        self.gate_head = nn.Sequential(nn.Linear(feature_dim, 1))

    def forward(self, user_info):
        # user embedding to modulate content
        user_norm = self.norm(user_info)
        user_emb = self.net(user_norm)            # [B, feature_dim]
        user_base = self.base_head(user_info)     # [B, 1]
        gate_logits = self.gate_head(user_emb)    # [B, 1]
        return user_emb, user_base, gate_logits


class UserAwareCBAN(nn.Module):
    """An enhanced CBAN where user features participate in multiple places:
    - user-conditioned dual attention (S depends on user)
    - FiLM-style feature-wise modulation of intermediate content features
    - final gating of the content contribution by user

    Expected inputs:
      visual_feature: [B, L_v, D] or [B, 1, D] depending on whether you use token-level visual features
      textual_feature: [B, L_t, D]
      user_info: [B, user_dim]

    Outputs:
      final_pred: [B, 1]
    """
    def __init__(self, feature_dim=768, user_dim=11, hidden_user=128, dropout=0.2):
        super().__init__()
        self.feature_dim = feature_dim

        # content embeddings (same as your CBAN)
        self.visual_embedding = nn.Linear(feature_dim, feature_dim)
        self.textual_embedding = nn.Linear(feature_dim, feature_dim)
        self.tanh = nn.Tanh()

        # dual-attention projections
        self.dual_attention_linear_1 = nn.Linear(feature_dim * 2, feature_dim)
        self.dual_attention_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        # cross-modal
        self.cross_modal_linear_1 = nn.Linear(feature_dim * 2, feature_dim)
        self.cross_modal_linear_2 = nn.Linear(feature_dim * 2, feature_dim)

        # small uni-modal heads (optional)
        self.uni_modal_linear_1 = nn.Linear(feature_dim, 1)
        self.uni_modal_linear_2 = nn.Linear(feature_dim, 1)

        # additional attention / pooling
        self.add_attention_linear_1 = nn.Linear(feature_dim, 1)
        self.add_attention_linear_2 = nn.Linear(feature_dim, 1)
        self.add_attention_linear_3 = nn.Linear(feature_dim, 1)

        # FiLM modulation heads (produce gamma and beta per modality from user embedding)
        self.film_gamma_v = nn.Linear(feature_dim, feature_dim)
        self.film_beta_v = nn.Linear(feature_dim, feature_dim)
        self.film_gamma_t = nn.Linear(feature_dim, feature_dim)
        self.film_beta_t = nn.Linear(feature_dim, feature_dim)

        # final prediction from concatenated pooled features
        self.predict_linear = nn.Linear(feature_dim * 2, 1)

        # user encoder
        self.user_encoder = UserEncoder(user_dim=user_dim, feature_dim=feature_dim, hidden=hidden_user, dropout=dropout)

        # optional small projection for attention S to incorporate user
        self.S_proj = nn.Linear(feature_dim + feature_dim, feature_dim)  # may combine visual+textual+user

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        """Forward pass.
        visual_feature: [B, Lv, D]
        textual_feature: [B, Lt, D]
        user_info: [B, user_dim]
        returns: final_pred [B, 1]
        """
        # encode user
        user_emb, user_base, gate_logits = self.user_encoder(user_info)  # user_emb: [B, D]

        # embed content
        V_e = self.visual_embedding(visual_feature)    # [B, Lv, D]
        V_e = self.tanh(V_e)
        T_e = self.textual_embedding(textual_feature) # [B, Lt, D]
        T_e = self.tanh(T_e)

        # ===== user-conditioned dual attention S =====
        # compute a user-aware compatibility map S between visual and textual tokens.
        # We'll compute a simple additive score that includes user context.

        # Expand user_emb to token dims and concatenate with token-level sums
        # Compute pairwise additive representation: for efficiency we do a broadcast approach
        # 1) compute pooled token summaries
        V_sum = V_e.mean(dim=1, keepdim=True)   # [B,1,D]
        T_sum = T_e.mean(dim=1, keepdim=True)   # [B,1,D]

        # tile user_emb to token axis to create a conditioning vector
        user_cond_v = user_emb.unsqueeze(1)     # [B,1,D]
        user_cond_t = user_emb.unsqueeze(1)     # [B,1,D]

        # Create S inputs: combine V tokens, T tokens and user (simple additive variant)
        # For pairwise attention, a practical approach is to compute attention from V->T and T->V separately

        # compute V->T attention scores (V queries, T keys) conditioned on user
        # shape adjustments for matmul: [B, Lv, D] @ [B, D, Lt] -> [B, Lv, Lt]
        Q_v = V_e + user_cond_v  # condition V tokens with user
        K_t = T_e + user_cond_t  # condition T tokens with user
        att_vt = torch.matmul(Q_v, K_t.transpose(1, 2)) / (self.feature_dim ** 0.5)  # [B, Lv, Lt]

        # similarly T->V
        Q_t = T_e + user_cond_t
        K_v = V_e + user_cond_v
        att_tv = torch.matmul(Q_t, K_v.transpose(1, 2)) / (self.feature_dim ** 0.5)  # [B, Lt, Lv]

        # softmax
        A_vt = torch.softmax(att_vt, dim=-1)
        A_tv = torch.softmax(att_tv, dim=-1)

        # positive and negative pooling as in your CBAN (retain sign semantics)
        T_p = torch.matmul(A_vt, T_e)            # [B, Lv, D]
        V_p = torch.matmul(A_tv, V_e)            # [B, Lt, D]

        T_n = torch.matmul(-1 * A_vt, T_e)
        V_n = torch.matmul(-1 * A_tv, V_e)

        # dual attention projections
        # bring pooled results to same token-axis shape: here we will pool along tokens to keep dims consistent
        T_cat = torch.cat([T_p, T_n], dim=-1)  # [B, Lv, 2D]
        V_cat = torch.cat([V_p, V_n], dim=-1)  # [B, Lt, 2D]

        # project
        T_star = self.dual_attention_linear_1(T_cat)  # [B, Lv, D]
        V_star = self.dual_attention_linear_2(V_cat)  # [B, Lt, D]
        T_star = self.tanh(T_star)
        V_star = self.tanh(V_star)

        # cross-modal fusion
        # concatenate original tokens with attended stars (align dims by repeating pooled star if needed)
        # we'll average-pool V_star and T_star into single token vectors for cross fusion
        V_star_pool = V_star.mean(dim=1, keepdim=True)  # [B,1,D]
        T_star_pool = T_star.mean(dim=1, keepdim=True)  # [B,1,D]

        V_f = self.cross_modal_linear_1(torch.cat([visual_feature, T_star_pool.expand_as(visual_feature)], dim=-1))
        T_f = self.cross_modal_linear_2(torch.cat([textual_feature, V_star_pool.expand_as(textual_feature)], dim=-1))
        V_f = self.tanh(V_f)
        T_f = self.tanh(T_f)

        # ===== FiLM modulation: let user_emb produce gamma/beta for each modality =====
        gamma_v = self.film_gamma_v(user_emb).unsqueeze(1)  # [B,1,D]
        beta_v = self.film_beta_v(user_emb).unsqueeze(1)
        gamma_t = self.film_gamma_t(user_emb).unsqueeze(1)
        beta_t = self.film_beta_t(user_emb).unsqueeze(1)

        # feature-wise affine
        V_f_mod = V_f * (1 + gamma_v) + beta_v
        T_f_mod = T_f * (1 + gamma_t) + beta_t

        # add a small attention pooling on modulated features
        alpha_v = torch.softmax(self.add_attention_linear_2(V_f_mod).transpose(1, 2), dim=-1)  # [B,1,Lv]
        V_f_star = torch.matmul(alpha_v, V_f_mod).squeeze(1)  # [B,D]

        alpha_t = torch.softmax(self.add_attention_linear_3(T_f_mod).transpose(1, 2), dim=-1)  # [B,1,Lt]
        T_f_star = torch.matmul(alpha_t, T_f_mod).squeeze(1)  # [B,D]

        # final content contribution
        content_concat = torch.cat([V_f_star, T_f_star], dim=-1)  # [B, 2D]
        content_contribution = self.predict_linear(content_concat)  # [B,1]

        # final gating using the gate logits from user encoder
        gate = torch.sigmoid(gate_logits)  # [B,1]

        final_pred = user_base + gate * content_contribution

        return final_pred

class ImprovedGatedModel(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):  # 增加了隐藏层维度和dropout
        super().__init__()
        
        # 用户特征分支（保持不变或稍加强化）
        self.user_network = nn.Sequential(
            nn.LayerNorm(11),
            nn.Linear(11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 内容特征分支
        self.content_network = nn.Sequential(
            nn.LayerNorm(768 * 2 + 11),
            nn.Linear(768 * 2 + 11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # 门控权重网络 - 新增！
        # 输入是两部分特征的拼接，输出一个0-1之间的权重值
        self.gate_network = nn.Sequential(
            nn.Linear(hidden_dim  * 2 + 11, hidden_dim // 2),  # 输入：两个分支的中间特征 + 原始用户信息
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 输出在0-1之间
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        visual_feature = visual_feature.squeeze()
        textual_feature = textual_feature.squeeze()

        # 1. 分别计算两个分支
        baseline_pred = self.user_network(user_info)
        
        combined_content = torch.cat([visual_feature, textual_feature, user_info], dim=1)
        content_contribution = self.content_network(combined_content)
        
        # 2. 提取中间层特征用于门控计算
        # 为了计算门控权重，我们需要两个分支的中间表示
        user_hidden = self.user_network[:4](user_info)  # 获取user_network第一个GELU之后的特征
        content_hidden = self.content_network[:4](combined_content)  # 同样获取content_network的中间特征
        
        # 3. 计算动态门控权重
        gate_input = torch.cat([user_hidden, content_hidden, user_info], dim=1)
        gate_weight = self.gate_network(gate_input)
        
        # 4. 动态加权融合
        final_pred = (1 - gate_weight) * baseline_pred + gate_weight * content_contribution
        
        return final_pred


class OnlyUserFuza(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.extract = nn.Sequential(
            nn.BatchNorm1d(11),
            nn.Linear(11, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, user_info):
        h = self.extract(user_info)
        out = self.pred_head(h)
        return out, h



# ------- ResCBAN（融合层的增强版本） -------
class ImprovedResCBAN(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        """
        content_net: 实例化的 CBAN（保持你原始实现）
        hidden_dim: 与 OnlyUser 的 hidden_dim 保持一致
        """
        super().__init__()
        self.user_network = ImprovedOnlyUser(input_dim=11, hidden_dim=hidden_dim, dropout=dropout)
        self.content_network = CBAN()  # your CBAN instance, outputs (B,1)

        # 把 content scalar 投影到 hidden_dim，便于与 user_hidden 做逐维 gate
        self.content_proj = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # vector gate：user_hidden -> elementwise gates (hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim)

        # 融合后再预测回 scalar
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        # optional small residual scale (learnable) to balance user_base 和 fusion
        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding=None, intere_feature_embedding=None, wonder_feature_embedding=None):
        """
        visual_feature / textual_feature: 传入 CBAN 所需的原始输入（你原先使用的 shape）
        score: (unused here) 保留接口一致性
        user_info: (B, 11)
        返回:
            final_pred: (B, 1)
        """
        # content from CBAN -> expected (B, 1)
        content = self.content_network(visual_feature, textual_feature)  # (B,1)

        # user scalar baseline + hidden vector
        user_base, user_hidden = self.user_network(user_info)  # (B,1), (B,hidden_dim)

        # project content to hidden_dim
        content_h = self.content_proj(content)  # (B, hidden_dim)

        # compute vector gate from user_hidden
        gate = torch.sigmoid(self.gate(user_hidden))  # (B, hidden_dim)

        # gated content (elementwise), then fuse with user_hidden
        gated_content = gate * content_h                # (B, hidden_dim)
        fused = user_hidden + gated_content             # (B, hidden_dim)

        # predict scalar from fused representation
        fusion_out = self.fusion_mlp(fused)             # (B, 1)

        # combine with user_base residual (learnable scale)
        final_pred = user_base * self.res_scale + fusion_out

        return final_pred
    




# ------------------------------
# 1. Modified CBAN (output hidden_dim instead of scalar)
# ------------------------------
class ImproveDoubleCBAN(nn.Module):
    def __init__(self, visual_dim=2048, textual_dim=384, common_dim=768, hidden_dim=64):
        super(ImproveDoubleCBAN, self).__init__()
        self.visual_dim = visual_dim
        self.textual_dim = textual_dim
        self.common_dim = common_dim  # 统一后的特征维度
        self.hidden_dim = hidden_dim

        # 投影到统一维度
        self.visual_proj = nn.Linear(visual_dim, common_dim)
        self.textual_proj = nn.Linear(textual_dim, common_dim)
        self.tanh = nn.Tanh()

        # Embedding layers (now operate on common_dim)
        self.visual_embedding = nn.Linear(common_dim, common_dim)
        self.textual_embedding = nn.Linear(common_dim, common_dim)

        # Dual attention
        self.dual_attention_linear_1 = nn.Linear(common_dim * 2, common_dim)
        self.dual_attention_linear_2 = nn.Linear(common_dim * 2, common_dim)

        # Cross-modal fusion
        self.cross_modal_linear_1 = nn.Linear(common_dim * 2, common_dim)
        self.cross_modal_linear_2 = nn.Linear(common_dim * 2, common_dim)

        # Unimodal scoring (not used in forward? can remove if unused)
        self.uni_modal_linear_1 = nn.Linear(common_dim, 1)
        self.uni_modal_linear_2 = nn.Linear(common_dim, 1)

        # Prediction head: output hidden_dim
        self.predict_linear = nn.Linear(common_dim * 2, hidden_dim)

        # Additional attention modules
        self.add_attention_linear_1 = nn.Linear(common_dim, 1)
        self.add_attention_linear_2 = nn.Linear(common_dim, 1)
        self.add_attention_linear_3 = nn.Linear(common_dim, 1)

        # Learnable attention bias matrices (shape: [1, common_dim])
        self.add_attention_matrix_1 = nn.Parameter(torch.randn(1, common_dim))
        self.add_attention_matrix_2 = nn.Parameter(torch.randn(1, common_dim))

    def forward(self, visual_feature, textual_feature):
        # Input shapes:
        # visual_feature: [B, 1, 2048]
        # textual_feature: [B, 1, 384]
        # --- Shape normalization ---
        # Handle visual_feature: ensure [B, 1, 2048]
        # print('shape of visual_feature:', visual_feature.shape)
        # print('shape of textual_feature:', textual_feature.shape)
        if visual_feature.dim() == 2:
            # shape [B, 2048] -> [B, 1, 2048]
            visual_feature = visual_feature.unsqueeze(1)
        elif visual_feature.dim() == 3:
            # 如果是 [B, L, 2048] 且 L != 1，取第一个 token
            if visual_feature.shape[1] != 1:
                visual_feature = visual_feature[:, :1, :]
        else:
            raise ValueError(f"Unexpected visual_feature dim: {visual_feature.dim()}")

        # Handle textual_feature: ensure [B, 1, 384]
        if textual_feature.dim() == 2:
            # shape [B, 384] -> [B, 1, 384]
            textual_feature = textual_feature.unsqueeze(1)
        elif textual_feature.dim() == 3:
            if textual_feature.shape[1] != 1:
                textual_feature = textual_feature[:, :1, :]
        else:
            raise ValueError(f"Unexpected textual_feature dim: {textual_feature.dim()}")
        # Step 1: Project to common dimension
        visual_common = self.visual_proj(visual_feature)      # [B, 1, 768]
        textual_common = self.textual_proj(textual_feature)  # [B, 1, 768]

        # print('shape of visual_common:', visual_common.shape)
        # print('shape of textual_common:', textual_common.shape) 

        # Step 2: Embedding + tanh
        visual_feature_emb = self.tanh(self.visual_embedding(visual_common))   # [B, 1, 768]
        textual_feature_emb = self.tanh(self.textual_embedding(textual_common)) # [B, 1, 768]

        # Step 3: Shared attention score S
        S = self.tanh(self.add_attention_linear_1(visual_feature_emb + textual_feature_emb))  # [B, 1, 1]

        # Compute positive/negative attention-weighted features
        # softmax over sequence dim (dim=1), but since seq_len=1, it's just 1

        # print('Shape of S:', S.shape)

        attn_weights = torch.softmax(S, dim=1)  # [B, 1, 1]

        # print('Shape of attn_weights:', attn_weights.shape)
        # print('Shape of textual_common:', textual_common.shape)
        T_p = torch.matmul(attn_weights, textual_common)       # [B, 1, 768]
        V_p = torch.matmul(attn_weights.transpose(1, 2), visual_common)  # [B, 1, 768] (same due to 1 token)

        T_n = torch.matmul(-attn_weights, textual_common)      # [B, 1, 768]
        V_n = torch.matmul(-attn_weights.transpose(1, 2), visual_common)  # [B, 1, 768]

        # Step 4: Dual attention fusion
        T_star = self.tanh(self.dual_attention_linear_1(torch.cat([T_p, T_n], dim=2)))  # [B, 1, 768]
        V_star = self.tanh(self.dual_attention_linear_2(torch.cat([V_p, V_n], dim=2)))  # [B, 1, 768]

        # Step 5: Cross-modal enhancement
        V_f = self.tanh(self.cross_modal_linear_1(torch.cat([visual_common, T_star], dim=2)))  # [B, 1, 768]
        T_f = self.tanh(self.cross_modal_linear_2(torch.cat([textual_common, V_star], dim=2)))  # [B, 1, 768]

        # Step 6: Final attention pooling
        alpha_v = self.tanh(self.add_attention_linear_2(V_f + self.add_attention_matrix_1))  # [B, 1, 1]
        V_f_star = torch.matmul(alpha_v.transpose(1, 2), V_f)  # [B, 1, 768]

        alpha_t = self.tanh(self.add_attention_linear_3(T_f + self.add_attention_matrix_2))  # [B, 1, 1]
        T_f_star = torch.matmul(alpha_t.transpose(1, 2), T_f)  # [B, 1, 768]

        # Step 7: Prediction
        fused = torch.cat([V_f_star, T_f_star], dim=2)  # [B, 1, 1536]
        output = self.predict_linear(fused)             # [B, 1, hidden_dim]
        output = output.squeeze(1)                      # [B, hidden_dim]

        return output

class ImprovedOnlyUser(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()
        # 提取隐藏表示
        self.extract = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 最终的 user 基线预测（scalar）
        self.pred_head = nn.Linear(hidden_dim, 1)

    def forward(self, user_info):
        """
        Args:
            user_info: (batch, input_dim)
        Returns:
            user_scalar: (batch, 1)
            user_hidden: (batch, hidden_dim)
        """
        h = self.extract(user_info)        # (B, hidden_dim)
        out = self.pred_head(h)            # (B, 1)
        return out, h

# ------------------------------
# 2. OnlyUser returns (scalar, hidden)
# ------------------------------
class ImproveDoubleOnlyUser(nn.Module):
    def __init__(self, input_dim=11, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.extract = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.pred_head = nn.Linear(hidden_dim, 1)

    def forward(self, user_info):
        hidden = self.extract(user_info)  # (B, hidden_dim)
        pred = self.pred_head(hidden)     # (B, 1)
        return pred, hidden

# ------------------------------
# 3. Optimized ResCBAN
# ------------------------------
class ImproveDoubleResCBAN(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.content_network = ImproveDoubleCBAN(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # vector gate
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # extra non-linear fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding=None, intere_feature_embedding=None, wonder_feature_embedding=None):
        
        # content is now (B, hidden_dim)
        content_h = self.content_network(visual_feature, textual_feature)

        # user_base (B,1), user_hidden (B,hidden_dim)
        user_base, user_hidden = self.user_network(user_info)

        # vector gate
        gate = torch.sigmoid(self.gate_layer(user_hidden))    # (B,hidden_dim)
        gated_content = gate * content_h                      # (B,hidden_dim)

        # fusion
        fused = user_hidden + gated_content
        fusion_pred = self.fusion_mlp(fused)                  # (B,1)

        final_pred = user_base * self.res_scale + fusion_pred
        return final_pred
    


class SoicalImproveDoubleResCBAN(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.content_network = ImproveDoubleCBAN(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # ----- 三个角度 embedding 投影 -----
        self.prac_proj = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # ----- 三角度 attention 聚合 -----
        self.aux_att = nn.Linear(hidden_dim, 1)

        # ----- 内容增强 gate -----
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # ===== 原有结构 =====
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.res_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        

        # --- 原 content CBAN ---
        content_h = self.content_network(visual_feature, textual_feature)  # (B, hidden_dim)

        # --- 原 user ---
        user_base, user_hidden = self.user_network(user_info)             # (B,1), (B,hidden_dim)

        # ------------------ 新增部分：融合三个角度 ------------------

        # 1) 投影
        prac_h   = self.prac_proj(prac_feature_embedding)     # (B,hidden_dim)
        intere_h = self.intere_proj(intere_feature_embedding) # (B,hidden_dim)
        wonder_h = self.wonder_proj(wonder_feature_embedding) # (B,hidden_dim)

        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1)  # (B,3,hidden_dim)

        # 2) attention 权重
        attn_score = self.aux_att(aux_stack)          # (B,3,1)
        attn = torch.softmax(attn_score, dim=1)       # (B,3,1)

        Aux_f = (attn * aux_stack).sum(dim=1)         # (B,hidden_dim)

        # 3) gate 控制增强大小：依赖 content + user_hidden
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)  # (B,2*hidden_dim)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in)) # (B,hidden_dim)

        # 4) 增强 content_h
        content_h = content_h + aux_gate * Aux_f     # (B,hidden_dim)

        # ------------------ 原结构保持不变 ------------------

        gate = torch.sigmoid(self.gate_layer(user_hidden))    # (B,hidden_dim)
        gated_content = gate * content_h

        fused = user_hidden + gated_content
        fusion_pred = self.fusion_mlp(fused)

        final_pred = user_base * self.res_scale + fusion_pred
        return final_pred


class MySocial(nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.content_network = ImproveDoubleCBAN(hidden_dim=hidden_dim)
        self.user_network = ImprovedOnlyUser(hidden_dim=hidden_dim)

        # ----- 三个角度 embedding 投影 -----
        self.prac_proj   = nn.Linear(768, hidden_dim)
        self.intere_proj = nn.Linear(768, hidden_dim)
        self.wonder_proj = nn.Linear(768, hidden_dim)

        # ----- 三角度 attention 聚合 -----
        self.aux_att = nn.Linear(hidden_dim, 1)

        # ----- 内容增强 gate -----
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # ===== 原有结构 =====
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # ⭐⭐⭐ 新增：每个样本的残差 gate
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1)

        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- content ---
        content_h = self.content_network(visual_feature, textual_feature)

        # --- user ---
        user_base, user_hidden = self.user_network(user_info)

        # ------------------ 三角度特征融合 ------------------
        prac_h = self.prac_proj(prac_feature_embedding)
        intere_h = self.intere_proj(intere_feature_embedding)
        wonder_h = self.wonder_proj(wonder_feature_embedding)

        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1)

        attn_score = self.aux_att(aux_stack)
        attn = torch.softmax(attn_score, dim=1)
        Aux_f = (attn * aux_stack).sum(dim=1)

        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))

        content_h = content_h + aux_gate * Aux_f

        # ------------------ user gate for content ------------------
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        fused = user_hidden + gated_content
        fusion_pred = self.fusion_mlp(fused)

        # ⭐⭐⭐ 每个样本一个 scale：依赖 content + user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1)  # (B, 2*hidden_dim)
        scale = torch.sigmoid(self.res_gate_layer(res_in))    # (B, 1)

        # ⭐⭐⭐ 自适应残差融合（per-sample）
        final_pred = scale * user_base + fusion_pred
        return final_pred



class SocialReviewResCBAN(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.content_network = ImproveDoubleCBAN(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # vector gate
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # extra non-linear fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.res_scale = nn.Parameter(torch.tensor(1.0))

        self.content_predict_linear = nn.Linear(hidden_dim, 1)
        self.res_scale_p = nn.Parameter(torch.tensor(0.0))
        self.res_scale_i = nn.Parameter(torch.tensor(0.0))
        self.res_scale_w = nn.Parameter(torch.tensor(0.0))

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        
        prac_feature_embedding = prac_feature_embedding.unsqueeze(1)
        intere_feature_embedding = intere_feature_embedding.unsqueeze(1)
        wonder_feature_embedding = wonder_feature_embedding.unsqueeze(1)
        content_p = self.content_network(visual_feature, prac_feature_embedding)
        content_i = self.content_network(visual_feature, intere_feature_embedding)
        content_w = self.content_network(visual_feature, wonder_feature_embedding)
        predict_p = self.content_predict_linear(content_p)
        predict_i = self.content_predict_linear(content_i)
        predict_w = self.content_predict_linear(content_w)


        # content is now (B, hidden_dim)
        content_h = self.content_network(visual_feature, textual_feature)

        # user_base (B,1), user_hidden (B,hidden_dim)
        user_base, user_hidden = self.user_network(user_info)

        # vector gate
        gate = torch.sigmoid(self.gate_layer(user_hidden))    # (B,hidden_dim)
        gated_content = gate * content_h                      # (B,hidden_dim)

        # fusion
        fused = user_hidden + gated_content
        fusion_pred = self.fusion_mlp(fused)                  # (B,1)

        final_pred = user_base * self.res_scale + fusion_pred + self.res_scale_p * predict_p + self.res_scale_i * predict_i + self.res_scale_w * predict_w
        return final_pred
    
