import torch.nn as nn
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import einsum, device
import math
import warnings
from torch.nn.init import _calculate_fan_in_and_fan_out
from timm.models.layers import DropPath
from mamba_ssm import Mamba

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def variance_scaling_(tensor, scale=1.0, mode='fan_in', distribution='normal'):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if mode == 'fan_in':
        denom = fan_in
    elif mode == 'fan_out':
        denom = fan_out
    elif mode == 'fan_avg':
        denom = (fan_in + fan_out) / 2

    variance = scale / denom

    if distribution == "truncated_normal":
        trunc_normal_(tensor, std=math.sqrt(variance) / .87962566103423978)
    elif distribution == "normal":
        tensor.normal_(std=math.sqrt(variance))
    elif distribution == "uniform":
        bound = math.sqrt(3 * variance)
        tensor.uniform_(-bound, bound)
    else:
        raise ValueError(f"invalid distribution {distribution}")


def lecun_normal_(tensor):
    variance_scaling_(tensor, mode='fan_in', distribution='truncated_normal')


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)


class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)

class SELayer(nn.Module):
    def __init__(self, channel3, drop_path=0.):
        super(SELayer, self).__init__()
        self.F_squeeze3 = nn.AdaptiveAvgPool2d((1, 1))
        self.F_ex3 = PreNorm(channel3, Mamba(d_model=channel3, d_state=16, d_conv=4, expand=2, bimamba_type="v2"))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, input):
        B, C, H, W = input.size()
        y3 = self.F_squeeze3(input).reshape(B, C, -1)
        y3 = self.drop_path(self.F_ex3(y3))
        y3 = y3.reshape(B, C, 1, 1)

        output = input * y3
        return output


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        out = self.net(x.permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1)


class MGSSM(nn.Module):
    def __init__(
            self,
            hdim,
            dim,
            patch_size=(16, 16),
            heads=8,
            shift_size=0,
            drop_path=0.
    ):
        super().__init__()
        self.blocks = nn.ModuleList([])
        self.attn = PreNorm(dim, Mamba(d_model=dim, d_state=16, d_conv=4, expand=2, bimamba_type="v2"))
        self.ffn = PreNorm(dim, FeedForward(dim=dim))
        self.shift_size = shift_size
        self.patch_size = patch_size
        self.SE = SELayer(1)
        self.attn1 = PreNorm(hdim, Mamba(d_model=hdim, d_state=16, d_conv=4, expand=2, bimamba_type="v2"))
        #self.attn2 = PreNorm(hdim, Mamba(d_model=hdim, d_state=16, d_conv=4, expand=2, bimamba_type="v2"))
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        """
        x: [b,h,w,c]
        mask: [b,h,w]
        return out: [b,h,w,c]
        """
        b, h, w, c = x.shape
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            # mask = torch.roll(mask, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        w_size = self.patch_size

        xx = rearrange(x, 'b (h hh) (w ww) c-> b (h w) (hh ww) c', hh=w_size[0], ww=w_size[1])
        even_indices = torch.arange(0, c, 2)  # 偶数索引: 0, 2, 4, ...
        odd_indices = torch.arange(1, c, 2)  # 奇数索引: 1, 3, 5, ...
        x1 = xx[..., even_indices]
        x2 = xx[..., odd_indices]
        x2 = x2.permute(0, 2, 1, 3)
        nh = h // w_size[0]
        mb, mh, mw, mc = x1.shape

        x1 = x1.reshape(mb, -1, mc)
        x1 = self.drop_path(self.attn1(x1))
        x1 = x1.reshape(mb, mh, mw, mc)
        x1 = rearrange(x1, 'b (h w) (hh ww) c-> b (h hh) (w ww) c', h=nh, hh=w_size[0], ww=w_size[1])

        x2 = x2.reshape(mb, -1, mc)
        x2 = self.drop_path(self.attn1(x2))
        x2 = x2.reshape(mb, mw, mh, mc)
        x2 = x2.permute(0, 2, 1, 3)
        x2 = rearrange(x2, 'b (h w) (hh ww) c-> b (h hh) (w ww) c', h=nh, hh=w_size[0], ww=w_size[1])

        x[..., even_indices] = x[..., even_indices] + x1
        x[..., odd_indices] = x[..., odd_indices] + x2

        #xg = x.clone()
        x = x.reshape(b, -1, c)
        x = self.drop_path(self.attn(x)) + x
        x = x.reshape(b, h, w, c)

        x = x.permute(0, 3, 1, 2)
        x = self.SE(x) + x
        x = x.permute(0, 2, 3, 1)


        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = self.ffn(x) + x

        return x


class S2MB(nn.Module):
    def __init__(
            self,
            hdim,
            dim,
            patch_size=(16, 16),
            heads=8,
            num_blocks=2,
    ):
        super().__init__()
        blocks = []
        for _ in range(num_blocks):
            blocks.append(
                MGSSM(hdim=hdim, heads=heads, dim=dim, patch_size=patch_size,
                      shift_size=0 if (_ % 2 == 0) else patch_size[0]))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        """
        x: [b,c,h,w]
        mask: [b,1,h,w]
        return x: [b,c,h,w]
        """
        x = x.permute(0, 2, 3, 1)
        #
        for block in self.blocks:
            x = block(x)
        x = x.permute(0, 3, 1, 2)
        return x

class S2M(nn.Module):
    def __init__(self, dim=16, stage=2, num_blocks=[1, 1, 2]):
        super(S2M, self).__init__()
        self.dim = dim
        self.stage = stage

        self.fb = FB(in_dim=32)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_stage = dim
        for i in range(stage):
            self.encoder_layers.append(nn.ModuleList([
                S2MB(hdim=dim_stage // 2, dim=dim_stage, num_blocks=num_blocks[i], heads=dim_stage // dim),
                nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False),
            ]))
            dim_stage *= 2

        # Bottleneck
        self.bottleneck = S2MB(
            hdim=dim_stage // 2, dim=dim_stage, heads=dim_stage // dim, num_blocks=num_blocks[-1], patch_size=(8, 8))

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                S2MB(hdim=dim_stage // 4, dim=dim_stage // 2, num_blocks=num_blocks[stage - 1 - i],
                       heads=(dim_stage // 2) // dim),
            ]))
            dim_stage //= 2

        # Output projection
        self.out_proj = nn.Conv2d(self.dim, dim, 3, 1, 1, bias=False)

        #### activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, v, z):
        """
        x: [b,c,h,w]
        mask: [b,c,h,w]
        return out:[b,c,h,w]
        """
        vz = self.fb(v, z)
        fea = vz

        # Encoder
        fea_encoder = []
        for (Blcok, FeaDownSample) in self.encoder_layers:
            fea = Blcok(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)

        # Decoder
        for i, (FeaUpSample, Blcok) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = fea + fea_encoder[self.stage - 1 - i]
            fea = Blcok(fea)

        # Output projection
        out = self.out_proj(fea) + vz
        return out

from torch.nn import init
class FB(nn.Module):
    def __init__(self, in_dim=16):
        super().__init__()
        self.shuffle_conv = nn.Parameter(torch.cat([torch.ones(16, 1, 1, 1), torch.zeros(16, 1, 1, 1)], dim=1))
        self.out = nn.Sequential(
            nn.Conv2d(in_dim, 16, 1, 1, 0),
            nn.GroupNorm(16, 16),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Conv2d(16, 16, 1, 1, 0),
            nn.GroupNorm(16, 16),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )
        self.apply(self.init_weights)

    def init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            init.normal_(m.weight.data, mean=0.0, std=0.01)
        elif isinstance(m, nn.GroupNorm):
            init.normal_(m.weight.data, 0.0, 0.01)
            init.normal_(m.bias.data, 0.0, 0.01)

    def forward(self, f1, f2):
        f = torch.cat([f1, f2], dim=1)
        f = rearrange(f, 'b (n c) h w -> b (c n) h w', n=2)
        out = F.conv2d(f, self.shuffle_conv, groups=16) + self.out(f)
        return out

class SimpleUDEnhanced(nn.Module):
    def __init__(self, in_ch=1, dim=16, use_attention=True, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        self.use_attention = use_attention

        # ---------- Encoder ----------
        # Encoder 1: 增加BatchNorm加速收敛
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_ch, dim, 3, 1, 1),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 1),  # 增加一层卷积增加容量
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.pool1 = nn.MaxPool2d(2)

        # Encoder 2
        self.enc2 = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 3, 1, 1),
            nn.BatchNorm2d(dim * 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim * 2, dim * 2, 3, 1, 1),
            nn.BatchNorm2d(dim * 2),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.pool2 = nn.MaxPool2d(2)

        # Encoder 3 (瓶颈)
        self.enc3 = nn.Sequential(
            nn.Conv2d(dim * 2, dim * 4, 3, 1, 1),
            nn.BatchNorm2d(dim * 4),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim * 4, dim * 4, 3, 1, 1),
            nn.BatchNorm2d(dim * 4),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # 瓶颈处的注意力 (可选)
        if use_attention:
            self.attn_bottleneck = nn.Sequential(
                nn.Conv2d(dim * 4, dim * 4 // 8, 1),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim * 4 // 8, dim * 4, 1),
                nn.Sigmoid()
            )
        else:
            self.attn_bottleneck = None

        # ---------- Decoder ----------
        # Decoder 3 (上采样到 e2 尺寸)
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(dim * 4, dim * 2, 4, 2, 1),
            nn.BatchNorm2d(dim * 2),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.dec3_conv = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 2, 3, 1, 1),
            nn.BatchNorm2d(dim * 2),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim * 2, dim * 2, 3, 1, 1),
            nn.BatchNorm2d(dim * 2),
            nn.LeakyReLU(0.1, inplace=True),
        )

        # Decoder 2 (上采样到 e1 尺寸)
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(dim * 2, dim, 4, 2, 1),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.dec2_conv = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 3, 1, 1),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.BatchNorm2d(dim),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.out_denoised = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim, 1, 3, 1, 1)
        )
        self.out_guidance = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(dim, 1, 3, 1, 1)
        )

        if use_residual:
            self.res_scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        input_x = x

        # ---------- Encoder ----------
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        e3 = self.enc3(p2)

        if self.attn_bottleneck is not None:
            attn = self.attn_bottleneck(e3)
            e3 = e3 * attn

        # ---------- Decoder ----------
        d2 = self.dec3(e3)
        # 尺寸对齐
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec3_conv(d2)

        d1 = self.dec2(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec2_conv(d1)

        # ---------- 输出 ----------
        denoised = self.out_denoised(d1)
        guidance = self.out_guidance(d1)

        if self.use_residual:
            denoised = input_x + self.res_scale * torch.tanh(denoised)
            guidance = torch.tanh(guidance)

        return denoised, guidance



class PatchMatcher(nn.Module):
    """Top-K相似patch检索"""

    def __init__(self, patch_size=8, stride=4, top_k=4):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.top_k = top_k

    def forward(self, ref_fea, nbr_fea):
        B, C, H, W = ref_fea.shape
        p = self.patch_size
        s = self.stride

        if H < p or W < p:
            ref_patches = ref_fea.view(B, C, -1).unsqueeze(1)
            nbr_patches = nbr_fea.view(B, C, -1).unsqueeze(1)
            sim = torch.bmm(ref_patches.permute(0, 2, 1), nbr_patches.permute(0, 2, 1).transpose(1, 2))
            k = min(self.top_k, sim.size(-1))
            top_sim, top_idx = torch.topk(sim, k=k, dim=2)
            return top_idx, top_sim

        n_h = (H - p) // s + 1
        n_w = (W - p) // s + 1
        n_patches = n_h * n_w

        ref_patches = F.unfold(ref_fea, kernel_size=p, stride=s)
        nbr_patches = F.unfold(nbr_fea, kernel_size=p, stride=s)

        ref_norm = F.normalize(ref_patches, dim=1)
        nbr_norm = F.normalize(nbr_patches, dim=1)

        sim = torch.bmm(ref_norm.permute(0, 2, 1), nbr_norm)
        k = min(self.top_k, sim.size(-1))
        top_sim, top_idx = torch.topk(sim, k=k, dim=2)

        return top_idx, top_sim


# ============================================================
# 4. Temporal Mamba
# ============================================================

class TemporalMamba(nn.Module):

    def __init__(self, dim=16, patch_size=8, stride=4, top_k=4, mamba_state=16):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.stride = stride
        self.top_k = top_k

        self.matcher = PatchMatcher(patch_size=patch_size, stride=stride, top_k=top_k)

        self.mamba = PreNorm(dim, Mamba(
            d_model=dim,
            d_state=mamba_state,
            d_conv=4,
            expand=2,
            bimamba_type="v2"
        ))

        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, 1, 0, bias=False),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x_t, x_j, guidance_t, guidance_j):
        B, C, H, W = x_t.shape

        if H < self.patch_size or W < self.patch_size:
            return x_t

        p = self.patch_size
        s = self.stride

        ref_fea = x_t * (guidance_t + 1e-6)
        nbr_fea = x_j * (guidance_j + 1e-6)

        top_idx, top_sim = self.matcher(ref_fea, nbr_fea)

        n_h = (H - p) // s + 1
        n_w = (W - p) // s + 1
        n_patches = n_h * n_w
        k = top_idx.size(-1)

        all_nbr_patches = F.unfold(x_j, kernel_size=p, stride=s)

        idx_flat = top_idx.reshape(B, -1)
        D = C * p * p
        selected = torch.gather(
            all_nbr_patches,
            dim=2,
            index=idx_flat.unsqueeze(1).expand(B, D, -1)
        )

        selected = selected.view(B, C, p * p, n_patches, k)
        selected = selected.permute(0, 3, 4, 1, 2).contiguous()
        selected = selected.view(B, n_patches, k, C, p, p)

        tokens = selected.mean(dim=[-2, -1])

        ref_patches = F.unfold(x_t, kernel_size=p, stride=s)
        ref_tokens = ref_patches.view(B, C, p * p, n_patches).mean(dim=2)
        ref_tokens = ref_tokens.permute(0, 2, 1).unsqueeze(2)

        all_tokens = torch.cat([tokens, ref_tokens], dim=2)
        all_tokens = all_tokens.view(B * n_patches, k + 1, C)

        aligned = self.mamba(all_tokens)
        fused = aligned[:, -1, :]
        fused = fused.view(B, n_patches, C)

        fused_reshaped = fused.permute(0, 2, 1).view(B, C, n_h, n_w)
        fused_upsampled = F.interpolate(fused_reshaped, size=(H, W), mode='bilinear', align_corners=False)

        out = fused_upsampled

        out = self.fusion(torch.cat([x_t, out], dim=1))
        return out


class ZSubproblem(nn.Module):

    def __init__(self, dim=16, nbr_frames=3, patch_size=8, stride=4, top_k=4):
        super().__init__()
        self.dim = dim
        self.nbr_frames = nbr_frames
        self.top_k = top_k

        self.temporal_mamba = TemporalMamba(
            dim=dim, patch_size=patch_size, stride=stride, top_k=top_k
        )

        self.mu2 = nn.Parameter(torch.tensor(0.1))

    def _compute_phiT_y(self, y_denoised, phi):
        return y_denoised * phi

    def _compute_phiT_phi(self, phi):
        return phi.pow(2).sum(dim=1, keepdim=True)

    def forward(self, denoised_seq, guidance_seq, Phi, x_prev):
        """
        y_seq: [B, N, H, W]
        Phi_seq: [B, N, C, H, W]
        x_prev: [B, C, H, W]
        return: z_t^k [B, C, H, W]
        """
        B, N, _, H, W = denoised_seq.shape
        _, C, _, _ = x_prev.shape
        center_idx = N // 2

        numerator = torch.zeros_like(x_prev)  # [B, C, H, W]

        denominator = torch.zeros_like(x_prev)  # [B, C, H, W]

        guid_t = guidance_seq[:, center_idx, :, :, :]  # [B, 1, H, W]
        phi_t = Phi  # [B, C, H, W]
        y_t_denoised = denoised_seq[:, center_idx, :, :, :]  # [B, 1, H, W]
        phiT_y_t = self._compute_phiT_y(y_t_denoised, phi_t)

        phiT_phi = self._compute_phiT_phi(phi_t)  # [B, 1, H, W]
        phiT_phi_exp = phiT_phi.expand(-1, C, -1, -1)  # [B, C, H, W]

        for j in range(N):
            phi_j = Phi  # [B, C, H, W]
            y_j_denoised = denoised_seq[:, j, :, :, :]  # [B, 1, H, W]
            guid_j = guidance_seq[:, j, :, :, :]  # [B, 1, H, W]

            if j != center_idx:

                phiT_y_j = self._compute_phiT_y(y_j_denoised, phi_j)  # [B, C, H, W]

                m_phiT_y = self.temporal_mamba(
                    x_t=phiT_y_t,
                    x_j=phiT_y_j,
                    guidance_t=guid_t,
                    guidance_j=guid_j
                )  # [B, C, H, W]
                numerator = numerator + m_phiT_y

                m_phiT_phi = self.temporal_mamba(
                    x_t=phiT_phi_exp,
                    x_j=phiT_phi_exp,
                    guidance_t=guid_t,
                    guidance_j=guid_j
                )  # [B, C, H, W]
                denominator = denominator + m_phiT_phi

        numerator = numerator + self.mu2 * x_prev

        denominator = denominator + self.mu2

        z = numerator / (denominator + 1e-6)

        return z

class SimpleDenoise(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.ud = SimpleUDEnhanced(in_ch=dim, dim=dim)

    def forward(self, y_seq):
        B, N, C, H, W = y_seq.shape

        denoised_seq = []
        guidance_seq = []

        for j in range(N):
            y_j = y_seq[:, j, :, :, :]
            denoised, guidance = self.ud(y_j)
            denoised_seq.append(denoised)
            guidance_seq.append(guidance)

        denoised_seq = torch.stack(denoised_seq, dim=1)  # [B, N, 1, H, W]
        guidance_seq = torch.stack(guidance_seq, dim=1)  # [B, N, 1, H, W]

        return denoised_seq, guidance_seq

def A(x, Phi):
    temp = x * Phi
    m = shift(temp)
    y = torch.sum(m, 1)
    return y

def At(y, Phi, nC=16, step=2):
    bs, row, col = y.shape
    y_shift = torch.zeros(bs, nC, row, row).cuda().float()
    for i in range(nC):
        y_shift[:, i, :, :] = y[:, :, step * i:step * i + col - (nC - 1) * step]
    x = y_shift * Phi
    return x

def shift(x, len_shift=2):
    [bs, nC, row, col] = x.shape
    # outputs = x.clone
    x = F.pad(x, [0, (nC - 1) * len_shift, 0, 0], mode='constant', value=0)
    for i in range(nC):
        x[:, i, :, :] = torch.roll(x[:, i, :, :], shifts=len_shift * i, dims=2)
    return x

class VSubproblem(nn.Module):
    def __init__(self, ):
        super().__init__()
        self.mu1 = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, y, Phi, Phi_s):
        Phi_x = A(x, Phi)
        v = x + At(torch.div(y - Phi_x, self.mu1 + Phi_s), Phi)
        return v


class TS2Mamba(nn.Module):
    def __init__(self, in_c=16, n_feat=16, nums_stages=5):
        super(TS2Mamba, self).__init__()

        self.nums_stages = nums_stages

        self.shallow_feat = nn.Conv2d(in_c, n_feat, 3, 1, 1, bias=True)

        self.fution = nn.Conv2d(32, 16, 1, padding=0, bias=True)
        self.sd = SimpleDenoise()

        self.vsub = nn.ModuleList([VSubproblem() for _ in range(nums_stages)])
        self.zsub = nn.ModuleList([ZSubproblem() for _ in range(nums_stages)])
        self.xsub = nn.ModuleList([S2M() for _ in range(nums_stages)])

    def initial(self, y, Phi):
        """
        :param y: [b,256,286]
        :param Phi: [b,16,256,286]
        :return: z: [b,16,256,256]
        """
        nC, step = 16, 2
        y = y / nC * 2
        bs, nf, row, col = y.shape
        y_shift = torch.zeros(bs, nf, nC, row, row).cuda().float()
        Phi_shift = torch.zeros(bs, nC, row, row).cuda().float()
        for i in range(nC):
            for j in range(nf):
                y_shift[:, j, i, :, :] = y[:, j, :, step * i:step * i + col - (nC - 1) * step]
            Phi_shift[:, i, :, :] = Phi[:, i, :, step * i:step * i + col - (nC - 1) * step]
        z = self.fution(torch.cat([y_shift[:, nf // 2, :, :, :], Phi_shift], dim=1))
        return z, Phi_shift, y_shift

    def forward(self, y, input_mask=None):
        B, N, H, W = y.size()
        Phi, Phi_T = input_mask  # 28 256 310
        x, Phi_shift, y_shift = self.initial(y, Phi)
        denoised_seq, guidance_seq = self.sd(y_shift)

        for i in range(self.nums_stages):
            v = self.vsub[i](x, y[:, N // 2, :, :], Phi_shift, Phi_T)
            z = self.zsub[i](denoised_seq, guidance_seq, Phi_shift, x)
            x = self.xsub[i](v, z)

        return x, guidance_seq[:, N // 2, :, :]

if __name__ == '__main__':
    net = TS2Mamba().cuda().float()
    input = torch.randn((1, 3, 256, 286)).cuda().float()
    m1 = torch.randn((1, 16, 256, 286)).cuda().float()
    m2 = torch.randn((1, 256, 286)).cuda().float()
    mask = (m1, m2)
    with torch.no_grad():
        out, out2 = net(input, mask)
    print(out.shape)