import torch
import torch.nn as nn
import torch.nn.functional as F


class SocialGatedModel(nn.Module):

    def __init__(self, hidden_dim=256, dropout=0.1):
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
            nn.LayerNorm(384 * 3 + 11),
            nn.Linear(384 * 3 + 11, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.res_scale = nn.Parameter(torch.tensor(1.0))
        

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):
        # 1. 分别得到用户基线和内容贡献
        baseline_pred = self.user_network(user_info)

        combined_content = torch.cat([prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding, user_info], dim=1)
        content_contribution = self.content_network(combined_content)
        
        
        # 3. 加权融合：最终预测 = (1-权重)*基线 + 权重*内容贡献
        final_pred =  baseline_pred * self.res_scale +  content_contribution
        
        return final_pred

# ------------------------------
# 1. Modified CBAN (output hidden_dim instead of scalar)
# ------------------------------
class ImproveDoubleCBAN(nn.Module):
    def __init__(self, visual_dim=2048, textual_dim=384, common_dim=512, hidden_dim=64):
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
    def __init__(self,  hidden_dim=64, dropout=0.3, du = 13):
        super().__init__()
        self.extract = nn.Sequential(
            nn.LayerNorm(du),
            nn.Linear(du, hidden_dim),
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
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # ----- 三个角度 embedding 投影 -----
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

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


class GatedBilinearEnhanceFusion(nn.Module):
    def __init__(self, v_dim=2048, t_dim=384, common_dim=512, hidden_dim=64):
        super().__init__()
        self.common_dim = common_dim

        # 1. 投影到共同维度
        self.v_proj = nn.Linear(v_dim, common_dim)
        self.t_proj = nn.Linear(t_dim, common_dim)
        
        # 2. 门控网络 (用于计算权重/重要性)
        # 输入是拼接后的特征 [2 * common_dim]
        self.gate_linear = nn.Linear(common_dim * 2, common_dim)
        
        # 3. 深度增强融合 MLP (模仿 CBAN 的深度结构)
        # 输入是原始 V/T 加上 Bilinear/Gated 特征 [3 * common_dim]
        self.enhancement_mlp = nn.Sequential(
            nn.Linear(common_dim * 3, common_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(common_dim, common_dim),
            nn.GELU()
        )

        # 4. 预测头
        self.final = nn.Linear(common_dim, hidden_dim)

    def forward(self, v, t):
        # 确保输入是 [B, D]
        v = v.squeeze(1)  # [B, 2048]
        t = t.squeeze(1)  # [B, 384]

        # Step 1: 投影并激活
        v_emb = torch.tanh(self.v_proj(v))  # [B, 512]
        t_emb = torch.tanh(self.t_proj(t))  # [B, 512]

        # Step 2: 乘法交互 (Bilinear/Hadamard Product)
        # 捕捉 V 和 T 的交集信息
        bilinear_feat = v_emb * t_emb  # [B, 512]

        # Step 3: 门控机制 (Gating)
        # 拼接 V 和 T 作为门控网络的输入
        gate_input = torch.cat([v_emb, t_emb], dim=1)  # [B, 1024]
        
        # 计算 Gating 权重 z (Sigmoid 输出 0 到 1)
        z = torch.sigmoid(self.gate_linear(gate_input))  # [B, 512]

        # Step 4: 动态加权融合
        # 融合后的特征 = 门控权重 * 乘法特征 + (1 - 门控权重) * 相加特征 (可选)
        fused_base = z * bilinear_feat + (1 - z) * (v_emb + t_emb)

        # Step 5: 深度增强 MLP
        # 再次拼接所有信息 (原始 V, 原始 T, 融合特征) 进行深度非线性增强
        enhanced_input = torch.cat([v_emb, t_emb, fused_base], dim=1) # [B, 1536]

        enhanced_output = self.enhancement_mlp(enhanced_input) # [B, 512]
        
        # Step 6: 最终预测
        return self.final(enhanced_output)  # [B, hidden_dim]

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
    
class SocialReviewResTransformer(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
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
    


class MySocialTransformer(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.5):
        super().__init__()
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # ----- 三个角度 embedding 投影 -----
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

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



class AdvancedMultimodalFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.5):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # --- 改进 2: 自适应残差 gate (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1)

        # --- 改进 3: 最终融合 MLP (输入维度变大) ---
        # 融合层采用拼接 (user_hidden + gated_content) -> 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2), # LayerNorm 维度翻倍
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # 改进: 最终融合采用拼接
        fused_in = torch.cat([user_hidden, gated_content], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in) # (B, 1)

        # --- 6. 自适应残差融合 (Adaptive Residual) ---
        # 计算 per-sample scale
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        # 自适应残差融合 (scale决定 user_base 的贡献)
        final_pred = scale * user_base + fusion_pred
        return final_pred
    


class AblatedMultimodalFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        # 负责 V+T 融合
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim) 
        # 负责用户特征提取
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # --- 三角度辅助模块全部移除 ---
        # (self.prac_proj, self.intere_proj, self.wonder_proj, self.aux_att_query_proj, self.aux_att, self.aux_gate_layer 均被移除)
        
        # --- 用户-内容门控 (不变) ---
        # 用于 user_hidden 门控 content_h
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # --- 自适应残差 gate (不变) ---
        # 用于计算残差权重 scale
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1)

        # --- 最终融合 MLP (不变) ---
        # 输入维度保持 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding=None, intere_feature_embedding=None, wonder_feature_embedding=None):
        # 注意: 辅助特征作为输入参数保留 (设置为 None)，但不会在函数体中使用。
        
        # --- 1. 核心特征提取 ---
        # content_h 变为纯粹的 V+T 融合特征
        content_h = self.content_network(visual_feature, textual_feature) # (B, hidden_dim)
        user_base, user_hidden = self.user_network(user_info)              # (B, 1), (B, hidden_dim)

        # --- 2. (三角度特征聚合逻辑已移除) ---
        # content_h 不再被 LLM 特征增强
        
        # --- 3. 用户门控和核心融合 ---
        
        # 用户 gate 决定 content_h 的重要性
        gate = torch.sigmoid(self.gate_layer(user_hidden)) # (B, hidden_dim)
        gated_content = gate * content_h                   # (B, hidden_dim)

        # 最终融合采用拼接
        fused_in = torch.cat([user_hidden, gated_content], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in)                   # (B, 1)

        # --- 4. 自适应残差融合 ---
        
        # 计算 per-sample scale
        res_in = torch.cat([content_h, user_hidden], dim=1) # 依赖纯 V+T 特征和 User 特征
        scale = torch.sigmoid(self.res_gate_layer(res_in)) # (B, 1)
        
        # 自适应残差融合
        final_pred = scale * user_base + fusion_pred
        return final_pred


class NoResidualFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        # 仍保留，但 user_base 将在 forward 中被忽略
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 三个角度 embedding 投影 (不变) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 用户引导的三角度 attention (不变) ---
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.aux_att = nn.Linear(hidden_dim, 1)

        # --- 内容增强 gate (不变) ---
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # ⭐⭐⭐ 移除：自适应残差 gate (self.res_gate_layer) ⭐⭐⭐

        # --- 最终融合 MLP (不变) ---
        # 输入维度保持 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info) # user_base 仍被计算，但将不被使用

        # --- 2. 用户引导的三角度聚合 (Auxiliary Feature) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) 
        
        attn_input = aux_stack + user_query 
        attn_score = self.aux_att(attn_input) 
        attn = torch.softmax(attn_score, dim=1)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 3. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        content_h = content_h + aux_gate * Aux_f 

        # --- 4. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        fused_in = torch.cat([user_hidden, gated_content], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in)                   # (B, 1)

        # ⭐⭐⭐ 移除：自适应残差融合逻辑 (scale calculation and final summation) ⭐⭐⭐

        # --- 5. 最终预测 (直接返回融合结果) ---
        final_pred = fusion_pred
        return final_pred
    


class StaticResidualFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.5, du=13):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        self.static_scale = nn.Parameter(torch.tensor(1.0))

        # --- 改进 3: 最终融合 MLP (输入维度变大) ---
        # 融合层采用拼接 (user_hidden + gated_content) -> 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2), # LayerNorm 维度翻倍
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # 改进: 最终融合采用拼接
        fused_in = torch.cat([user_hidden, gated_content], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in) # (B, 1)

        
        # 自适应残差融合 (scale决定 user_base 的贡献)
        final_pred = self.static_scale * user_base + fusion_pred
        return final_pred
    

class InterpretableResidualFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred

class InterpretableResidualFusionNoScale(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred



class NoSocialInterpretableResidualFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)


        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred


class NoSocialStaticResidualFusion(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du=13):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        self.static_scale = nn.Parameter(torch.tensor(1.0))

        # --- 改进 3: 最终融合 MLP (输入维度变大) ---
        # 融合层采用拼接 (user_hidden + gated_content) -> 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2), # LayerNorm 维度翻倍
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)


        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # 改进: 最终融合采用拼接
        fused_in = torch.cat([user_hidden, gated_content], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in) # (B, 1)

        
        # 自适应残差融合 (scale决定 user_base 的贡献)
        final_pred = self.static_scale * user_base + fusion_pred
        return final_pred





class FinalModel(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # 增强 content_h
        content_h = content_h + Aux_f 

        # --- 5. 用户门控和核心融合 ---
        # gate = torch.sigmoid(self.gate_layer(user_hidden))
        # gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(content_h) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred
    


class NoSocialFinalModel(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3):
        super().__init__()
        

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim)


        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 5. 用户门控和核心融合 ---
        # gate = torch.sigmoid(self.gate_layer(user_hidden))
        # gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(content_h) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred


class NoResidualFinalModel(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # --- 核心网络 (不变) ---
        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        # 仍保留，但 user_base 将在 forward 中被忽略
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 三个角度 embedding 投影 (不变) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 用户引导的三角度 attention (不变) ---
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.aux_att = nn.Linear(hidden_dim, 1)

        # --- 内容增强 gate (不变) ---
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)

        # ⭐⭐⭐ 移除：自适应残差 gate (self.res_gate_layer) ⭐⭐⭐

        # --- 最终融合 MLP (不变) ---
        # 输入维度保持 2 * hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info) # user_base 仍被计算，但将不被使用

        # --- 2. 用户引导的三角度聚合 (Auxiliary Feature) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) 
        
        attn_input = aux_stack + user_query 
        attn_score = self.aux_att(attn_input) 
        attn = torch.softmax(attn_score, dim=1)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 3. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        content_h = content_h + aux_gate * Aux_f 

        # --- 4. 用户门控和核心融合 ---
        # gate = torch.sigmoid(self.gate_layer(user_hidden))
        # gated_content = gate * content_h

        fused_in = torch.cat([user_hidden, content_h], dim=1) # (B, 2*hidden_dim)
        fusion_pred = self.fusion_mlp(fused_in)                   # (B, 1)

        # ⭐⭐⭐ 移除：自适应残差融合逻辑 (scale calculation and final summation) ⭐⭐⭐

        # --- 5. 最终预测 (直接返回融合结果) ---
        final_pred = fusion_pred
        return final_pred
    




class noPrac(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du = du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred




class NoIntere(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du = du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h,  wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred
    


class NoWonder(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du = du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        res_in = torch.cat([content_h, user_hidden], dim=1) 
        scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = scale * user_base + fusion_pred
        return final_pred
    





class NoAdapt(nn.Module):
    def __init__(self, hidden_dim=128, dropout=0.3, du = 13):
        super().__init__()
        
        # ... (所有核心网络和辅助注意力组件保持不变) ...

        self.content_network = GatedBilinearEnhanceFusion(hidden_dim=hidden_dim)
        self.user_network = ImproveDoubleOnlyUser(hidden_dim=hidden_dim, du=du)

        # --- 三个角度 embedding 投影 (LLM Features) ---
        self.prac_proj   = nn.Linear(384, hidden_dim)
        self.intere_proj = nn.Linear(384, hidden_dim)
        self.wonder_proj = nn.Linear(384, hidden_dim)

        # --- 改进 1: 用户引导的三角度 attention ---
        # Query 投影层 (将 user_hidden 投影成 attention query)
        self.aux_att_query_proj = nn.Linear(hidden_dim, hidden_dim)
        # Attention 评分层 (计算 Query 和 Key 之间的分数)
        self.aux_att = nn.Linear(hidden_dim, 1) # Key/Value 维度是 hidden_dim

        # --- 内容增强 gate (不变) ---
        # 用于门控 LLM 聚合特征 Aux_f 注入 content_h
        self.aux_gate_layer = nn.Linear(hidden_dim * 2, hidden_dim)

        # --- 用户-内容门控 (不变) ---
        self.gate_layer = nn.Linear(hidden_dim, hidden_dim)
        # ... (Auxiliary features, attention, and gates init remain the same) ...

        # --- 核心修改：Fusion MLP 输入维度减半 ---
        # 现在只接收 gated_content，维度为 hidden_dim
        self.fusion_mlp = nn.Sequential(
            nn.LayerNorm(hidden_dim), # LayerNorm 维度减半
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1) # 增加深度以弥补信息损失
        )
        
        # --- 残差组件保留 (不变) ---
        # self.res_gate_layer = nn.Linear(hidden_dim * 2, 1) 
        
    def forward(self, visual_feature, textual_feature, score, user_info,
                prac_feature_embedding, intere_feature_embedding, wonder_feature_embedding):

        # ... (特征提取，内容增强，用户门控逻辑保持不变) ...
        
        # ... (Content_h enhancement and gating to get gated_content) ...
        # --- 1. 核心特征提取 ---
        content_h = self.content_network(visual_feature, textual_feature)
        user_base, user_hidden = self.user_network(user_info)

        # --- 2. 三角度特征投影 (LLM Features) ---
        prac_h   = torch.tanh(self.prac_proj(prac_feature_embedding))
        intere_h = torch.tanh(self.intere_proj(intere_feature_embedding))
        wonder_h = torch.tanh(self.wonder_proj(wonder_feature_embedding))

        # --- 3. 改进: 用户引导的三角度聚合 ---
        # 堆叠 LLM 特征作为 Key/Value (B, 3, hidden_dim)
        aux_stack = torch.stack([prac_h, intere_h, wonder_h], dim=1) 
        
        # 计算 Attention Query: 基于 user_hidden 
        user_query = self.aux_att_query_proj(user_hidden).unsqueeze(1) # (B, 1, hidden_dim)

        # 计算 Attention Score: 将 Query 和 LLM Key 相加后计算分数
        # 使用广播机制将 user_query (B, 1, D) 加到 aux_stack (B, 3, D) 上
        attn_input = aux_stack + user_query 
        
        attn_score = self.aux_att(attn_input) # (B, 3, 1)
        attn = torch.softmax(attn_score, dim=1)
        
        # 聚合：(B, 3, 1) * (B, 3, D) -> sum over dim=1 -> (B, D)
        Aux_f = (attn * aux_stack).sum(dim=1) 

        # --- 4. 辅助特征注入核心内容 ---
        aux_gate_in = torch.cat([content_h, user_hidden], dim=1)
        aux_gate = torch.sigmoid(self.aux_gate_layer(aux_gate_in))
        
        # 增强 content_h
        content_h = content_h + aux_gate * Aux_f 

        # --- 5. 用户门控和核心融合 ---
        gate = torch.sigmoid(self.gate_layer(user_hidden))
        gated_content = gate * content_h

        # ⭐⭐⭐ 核心修改: Fusion MLP 输入只使用 gated_content ⭐⭐⭐
        fusion_pred = self.fusion_mlp(gated_content) # 输入维度为 hidden_dim

        # --- 自适应残差融合 (保留) ---
        # scale 的输入仍使用 content_h 和 user_hidden
        # res_in = torch.cat([content_h, user_hidden], dim=1) 
        # scale = torch.sigmoid(self.res_gate_layer(res_in)) 
        
        final_pred = user_base + fusion_pred
        return final_pred