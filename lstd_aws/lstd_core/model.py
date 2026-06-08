# lstd_core/model.py

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import MultiheadAttention
import torch.distributions as D
from einops import rearrange

from .components import TS2VecEncoderWrapper, Base_Net, NPTransitionPrior
from .config import LSTDModelConfig
from .fsnet import TSEncoder


class net(nn.Module):
    def __init__(self, args: LSTDModelConfig, device: torch.device | None = None):
        super().__init__()
        self.device = device or torch.device("cpu")
        self.args = args
        self.hidden_dim = args.hidden_dim
        self.hidden_layers = args.hidden_layers
        self.dropout = args.dropout
        self.depth = args.depth
        self.activation = args.activation
        self.lags = args.lags
        self.stationary_transition_prior = NPTransitionPrior(lags=self.args.lags,
                                                             latent_size=self.args.enc_in,
                                                             num_layers=1,
                                                             hidden_dim=self.args.hidden_dim).to(self.device)
        if args.mode == 'time':
            encoder = TSEncoder(
                args,
                input_dims=args.seq_len,
                output_dims=320,  # standard ts2vec backbone value
                hidden_dims=64,  # standard ts2vec backbone value
                depth=args.depth)
            self.encoder = TS2VecEncoderWrapper(encoder, mask='all_true').to(self.device)
            # self.zs_std = nn.Linear(args.seq_len, 320).to(self.device)

            self.regressor = Base_Net(2 * self.args.pred_len, self.args.pred_len, self.hidden_dim, args.enc_in, args.enc_in,
                                      is_mean_std=False, activation=args.activation,
                                      layer_norm=False, c_type="None", drop_out=self.dropout,
                                      layer_nums=self.hidden_layers).to(self.device)

            self.zs_rec = nn.Linear(320, 2 * args.seq_len).to(self.device)
            self.x_rec = nn.Linear(2 * args.seq_len, args.seq_len).to(self.device)
            self.zs_pred = nn.Linear(args.seq_len, 2 * args.pred_len).to(self.device)
            # self.zs_pred = Base_Net(args.seq_len, 2 * args.pred_len, self.hidden_dim, args.enc_in, args.enc_in,
            #                        is_mean_std=False, activation="gelu",
            #                          layer_norm=True, c_type="None", drop_out=0, layer_nums=2).to(self.device)

            self.x_pred = nn.Linear(args.pred_len, args.pred_len).to(self.device)

            # self.zd_rec = nn.Linear(self.args.seq_len, 2 * args.seq_len).to(self.device)
            self.zd_rec = Base_Net(self.args.seq_len, 2 * args.seq_len, self.hidden_dim, args.enc_in, args.enc_in,
                                   is_mean_std=False, activation=args.activation,
                                   layer_norm=True, c_type="None", drop_out=self.dropout, layer_nums=self.hidden_layers).to(
                self.device)

            self.zd_pred = nn.Linear(self.args.seq_len, 2 * args.pred_len).to(self.device)
            self.attention = MultiheadAttention(embed_dim=args.enc_in, num_heads=1).to(self.device)
        else:
            encoder = TSEncoder(
                args,
                input_dims=args.enc_in,
                output_dims=320,  # standard ts2vec backbone value
                hidden_dims=64,  # standard ts2vec backbone value
                depth=args.depth)
            self.encoder = TS2VecEncoderWrapper(encoder, mask='all_true').to(self.device)
            # self.zs_std = nn.Linear(args.seq_len, 320).to(self.device)

            self.regressor = Base_Net(2 * self.args.enc_in, self.args.enc_in, self.hidden_dim, 2 * args.enc_in,
                                      args.enc_in,
                                      is_mean_std=False, activation=args.activation,
                                      layer_norm=False, c_type="type1", drop_out=self.dropout,
                                      layer_nums=self.hidden_layers).to(self.device)

            self.zs_rec = nn.Linear(320, 2 * args.enc_in).to(self.device)
            self.x_rec = nn.Linear(2 * args.enc_in, args.enc_in).to(self.device)
            self.zs_pred = nn.Linear(args.seq_len, 2 * args.pred_len).to(self.device)

            self.x_pred = nn.Linear(args.pred_len, args.pred_len).to(self.device)

            # self.zd_rec = nn.Linear(self.args.seq_len, 2 * args.seq_len).to(self.device)
            self.zd_rec = Base_Net(self.args.enc_in, 2 * args.enc_in, self.hidden_dim, self.args.enc_in,
                                   2 * args.enc_in,
                                   is_mean_std=False, activation=args.activation,
                                   layer_norm=True, c_type="type1", drop_out=self.dropout,
                                   layer_nums=self.hidden_layers).to(
                self.device)

            self.zd_pred = nn.Linear(self.args.seq_len, 2 * args.pred_len).to(self.device)

            self.attention = MultiheadAttention(embed_dim=args.enc_in, num_heads=1).to(self.device)

        self.stationary_dist_mean: torch.Tensor
        self.stationary_dist_var: torch.Tensor
        self.register_buffer('stationary_dist_mean', torch.zeros(self.args.enc_in).to(self.device))
        self.register_buffer('stationary_dist_var', torch.eye(self.args.enc_in).to(self.device))
        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
        is_training: bool | None = None,
        return_feature: bool = False,
        *,
        sample_latents: bool | None = None,
        include_kl: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del return_feature
        if is_training is None:
            is_training = self.training if sample_latents is None else bool(sample_latents)
        if include_kl is False:
            is_training = False

        if self.args.mode == 'time':
            zs_ = self.encoder.encoder.forward_time(x)
            zs_ = self.zs_rec(zs_)
            zd_ = self.zd_rec(x.float()).permute(0, 2, 1)
            # print(zs_mean.shape)
            zs_rec_mean, zs_rec_std = zs_[:, :, :self.args.seq_len], self.sigmoid(zs_[:, :, -self.args.seq_len:])
            zd_rec_mean, zd_rec_std = zd_[:, :, :self.args.seq_len], self.sigmoid(zd_[:, :, -self.args.seq_len:])
            # print(zs_std.shape)
            if is_training:
                # zs_std =  self.zs_std(x.permute(0, 2, 1).float())
                # zs_std = self.sigmoid(zs_std)
                zs_rec = self.__reparametrize(zs_rec_mean, zs_rec_std)
                zd_rec = self.__reparametrize(zd_rec_mean, zd_rec_std)
            else:
                zs_rec = zs_rec_mean
                zd_rec = zd_rec_mean
            zs_pred = self.zs_pred(zs_rec)
            zd_pred = self.zd_pred(zd_rec)
            zs_pred_mean, zs_pred_std = zs_pred[:, :, :self.args.pred_len], self.sigmoid(zs_[:, :, -self.args.pred_len:])
            zd_pred_mean, zd_pred_std = zd_pred[:, :, :self.args.pred_len], self.sigmoid(zd_[:, :, -self.args.pred_len:])
            if is_training:
                # zs_pred_std =  self.zs_std(x.permute(0, 2, 1).float())
                # zs_std = self.sigmoid(zs_std)
                zs_pred_rec = self.__reparametrize(zs_pred_mean, zs_pred_std)
                zd_pred_rec = self.__reparametrize(zd_pred_mean, zd_pred_std)
            else:
                zs_pred_rec = zs_pred_mean
                zd_pred_rec = zd_pred_mean
            x_rec = self.x_rec(torch.cat([zs_rec, zd_rec], dim=-1)).transpose(1, 2)
            # y = self.regressor(zs_pred_rec).transpose(1, 2)

            y = self.regressor(torch.cat([zs_pred_rec, zd_pred_rec], dim=-1).transpose(1, 2))
            zs_q1 = zs_rec[:, :, :(self.args.seq_len // 2)].permute(0, 2, 1)
            zs_q2 = zs_rec[:, :, -(self.args.seq_len // 2):].permute(0, 2, 1)
        else:
            zs_ = self.encoder.encoder.forward_time(x.permute(0, 2, 1))  # B * T *  320
            zs_ = self.zs_rec(zs_)  # B * T *(2* dim)
            zd_ = self.zd_rec(x.float())  # B * T * (2*dim)
            # print(zs_mean.shape)
            zs_rec_mean, zs_rec_std = zs_[:, :, :self.args.enc_in], self.sigmoid(zs_[:, :, -self.args.enc_in:])
            zd_rec_mean, zd_rec_std = zd_[:, :, :self.args.enc_in], self.sigmoid(zd_[:, :, -self.args.enc_in:])
            # print(zs_std.shape)
            if is_training:
                # zs_std =  self.zs_std(x.permute(0, 2, 1).float())
                # zs_std = self.sigmoid(zs_std)
                zs_rec = self.__reparametrize(zs_rec_mean, zs_rec_std)  # B * T * dim
                zd_rec = self.__reparametrize(zd_rec_mean, zd_rec_std)  # B * T * dim
            else:
                zs_rec = zs_rec_mean
                zd_rec = zd_rec_mean
            zs_pred = self.zs_pred(zs_rec.permute(0, 2, 1))  # B * dim * 2T
            zd_pred = self.zd_pred(zd_rec.permute(0, 2, 1))  # B * dim * 2T
            zs_pred_mean, zs_pred_std = zs_pred[:, :, :self.args.pred_len].permute(0, 2, 1), self.sigmoid(
                zs_pred[:, :, -self.args.pred_len:].permute(0, 2, 1))
            zd_pred_mean, zd_pred_std = zd_pred[:, :, :self.args.pred_len].permute(0, 2, 1), self.sigmoid(
                zd_pred[:, :, -self.args.pred_len:].permute(0, 2, 1))  # B * T * dim
            if is_training:
                # zs_pred_std =  self.zs_std(x.permute(0, 2, 1).float())
                # zs_std = self.sigmoid(zs_std)
                zs_pred_rec = self.__reparametrize(zs_pred_mean, zs_pred_std)
                zd_pred_rec = self.__reparametrize(zd_pred_mean, zd_pred_std)
            else:
                zs_pred_rec = zs_pred_mean
                zd_pred_rec = zd_pred_mean
            x_rec = self.x_rec(torch.cat([zs_rec, zd_rec], dim=-1))
            # y = self.regressor(zs_pred_rec).transpose(1, 2)

            y = self.regressor(torch.cat([zs_pred_rec, zd_pred_rec], dim=-1))

            zs_q1 = zs_rec[:, :(self.args.seq_len // 2), :]
            zs_q2 = zs_rec[:, -(self.args.seq_len // 2):, :]


        _, weights1 = self.attention(zs_q1, zs_q1, zs_q1)
        _, weights2 = self.attention(zs_q2, zs_q2, zs_q2)
        L2_loss = torch.mean((weights1 - weights2) ** 2)
        L1_loss = x.new_tensor(0.0)
        for _, param in self.zd_pred.named_parameters():
            L1_loss = torch.abs(param).sum()
        if is_training:
            if self.args.mode == 'time':
                zs_kl_loss = self.kl_loss(torch.cat([zs_rec_mean, zs_pred_mean], dim=2).permute(0, 2, 1),
                                          torch.cat([zs_rec_std, zs_pred_std], dim=2).permute(0, 2, 1),
                                          torch.cat([zs_rec, zs_pred_rec], dim=2).permute(0, 2, 1))

                zd_kl_loss = self.kl_loss(torch.cat([zd_rec_mean, zd_pred_mean], dim=2).permute(0, 2, 1),
                                          torch.cat([zd_rec_std, zd_pred_std], dim=2).permute(0, 2, 1),
                                          torch.cat([zd_rec, zd_pred_rec], dim=2).permute(0, 2, 1))

                other_loss = zs_kl_loss * self.args.zc_kl_weight + zd_kl_loss * self.args.zd_kl_weight + self.args.L1_weight * L1_loss + self.args.L2_weight * L2_loss
            else:
                zs_kl_loss = self.kl_loss(torch.cat([zs_rec_mean, zs_pred_mean], dim=1),
                                          torch.cat([zs_rec_std, zs_pred_std], dim=1),
                                          torch.cat([zs_rec, zs_pred_rec], dim=1))

                zd_kl_loss = self.kl_loss(torch.cat([zd_rec_mean, zd_pred_mean], dim=1),
                                          torch.cat([zd_rec_std, zd_pred_std], dim=1),
                                          torch.cat([zd_rec, zd_pred_rec], dim=1))

                other_loss = zs_kl_loss * self.args.zc_kl_weight + zd_kl_loss * self.args.zd_kl_weight + self.args.L1_weight * L1_loss + self.args.L2_weight * L2_loss
        else:
            other_loss = self.args.L1_weight * L1_loss + self.args.L2_weight * L2_loss

        return x_rec, rearrange(y, 'b t d -> b (t d)'), other_loss

    @property
    def stationary_dist(self) -> D.MultivariateNormal:
        # Noise density function
        return D.MultivariateNormal(self.stationary_dist_mean, self.stationary_dist_var)

    def __reparametrize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + std * eps
        return z

    def kl_loss(self, mus: torch.Tensor, logvars: torch.Tensor, z_est: torch.Tensor) -> torch.Tensor:
        lags_and_length = z_est.shape[1]
        q_dist = D.Normal(mus, torch.exp(logvars / 2))
        log_qz = q_dist.log_prob(z_est)

        # Past KLD
        p_dist = D.Normal(torch.zeros_like(
            mus[:, :self.lags]), torch.ones_like(logvars[:, :self.lags]))
        log_pz_normal = torch.sum(
            torch.sum(p_dist.log_prob(z_est[:, :self.lags]), dim=-1), dim=-1)
        log_qz_normal = torch.sum(
            torch.sum(log_qz[:, :self.lags], dim=-1), dim=-1)
        kld_normal = log_qz_normal - log_pz_normal
        kld_normal = kld_normal.mean()
        # Future KLD
        log_qz_laplace = log_qz[:, self.lags:]
        residuals, logabsdet = self.stationary_transition_prior(z_est)
        log_pz_laplace = torch.sum(self.stationary_dist.log_prob(
            residuals), dim=1) + logabsdet.sum(dim=1)
        kld_laplace = (
                              torch.sum(torch.sum(log_qz_laplace, dim=-1), dim=-1) - log_pz_laplace) / (
                              lags_and_length - self.lags)
        kld_laplace = kld_laplace.mean()
        loss = (kld_normal + kld_laplace)
        return loss

    def store_grad(self) -> None:
        for _, layer in self.encoder.named_modules():
            if 'PadConv' in type(layer).__name__:
                # print('{} - {}'.format(name, type(layer).__name__))
                store_grad = getattr(layer, "store_grad", None)
                if callable(store_grad):
                    store_grad()


LSTDNet = net

__all__ = ["net", "LSTDNet"]
