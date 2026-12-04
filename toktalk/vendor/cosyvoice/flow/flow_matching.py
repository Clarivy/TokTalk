# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Zhihao Du)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch

from toktalk.vendor.matcha.models.components.flow_matching import BASECFM


class ConditionalCFM(BASECFM):
    def __init__(self, in_channels, cfm_params, n_spks=1, spk_emb_dim=64, estimator: torch.nn.Module = None, style_encoder: torch.nn.Module = None):
        super().__init__(
            n_feats=in_channels,
            cfm_params=cfm_params,
            n_spks=n_spks,
            spk_emb_dim=spk_emb_dim,
        )
        self.t_scheduler = cfm_params.t_scheduler
        self.training_cfg_rate = cfm_params.training_cfg_rate
        self.inference_cfg_rate = cfm_params.inference_cfg_rate
        in_channels = in_channels + (spk_emb_dim if n_spks > 0 else 0)
        # Just change the architecture of the estimator here
        self.estimator = estimator
        self.style_encoder = style_encoder
        # self.freeze_parameters(self.style_encoder)
    
    def freeze_parameters(self, model: torch.nn.Module):
        for param in model.parameters():
            param.requires_grad = False
    
    @torch.inference_mode()
    def forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, noise=None):
        """Forward diffusion

        Args:
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            n_timesteps (int): number of diffusion steps
            temperature (float, optional): temperature for scaling noise. Defaults to 1.0.
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes

        Returns:
            sample: generated mel-spectrogram
                shape: (batch_size, n_feats, mel_timesteps)
        """
        if noise is None:
            z = torch.randn_like(mu) * temperature
        else:
            z = noise * temperature
        
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        if self.t_scheduler == 'cosine':
            t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond)

    @torch.inference_mode()
    def inpaint(self, mu: torch.Tensor, mask: torch.Tensor, n_timesteps: int, 
                inpainting_latent: torch.Tensor, inpainting_mask: torch.Tensor,
                temperature: float = 1.0, spks: torch.Tensor = None, 
                cond: torch.Tensor = None, noise: torch.Tensor = None) -> torch.Tensor:
        """
        Generates a mel-spectrogram by in-painting missing regions.

        Args:
            mu (torch.Tensor): Output of the encoder, shape: (B, n_feats, T).
            mask (torch.Tensor): Output mask, shape: (B, 1, T).
            n_timesteps (int): Number of ODE steps.
            inpainting_latent (torch.Tensor): The ground truth data for the known regions of the spectrogram.
                Should have the same shape as `mu`.
            inpainting_mask (torch.Tensor): A binary mask indicating the known regions. 
                '1' for known parts, '0' for parts to be generated. Shape should be broadcastable to `mu`, e.g., (B, 1, T) or (B, n_feats, T).
            temperature (float, optional): Scaling factor for initial noise. Defaults to 1.0.
            spks (torch.Tensor, optional): Speaker embeddings. Defaults to None.
            cond: Not used but kept for future purposes.
            noise (torch.Tensor, optional): Initial noise. If None, generated randomly.

        Returns:
            torch.Tensor: The generated and in-painted mel-spectrogram.
        """
        if noise is None:
            z = torch.randn_like(mu) * temperature
        else:
            z = noise * temperature
        
        # The initial state x_0 is a combination of noise in the unknown region
        # and the "noised" known part at t=0, which is simply noise.
        # This ensures the process starts from a pure noise distribution.
        x0 = z

        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device)
        if self.t_scheduler == 'cosine':
            t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
            
        return self.solve_euler_inpaint(
            z=x0, 
            t_span=t_span, 
            mu=mu, 
            mask=mask, 
            spks=spks, 
            cond=cond,
            inpainting_latent=inpainting_latent,
            inpainting_mask=inpainting_mask,
        )

    def solve_euler(self, x, t_span, mu, mask, spks, cond):
        """
        Fixed euler solver for ODEs.
        Args:
            x (torch.Tensor): random noise
            t_span (torch.Tensor): n_timesteps interpolated
                shape: (n_timesteps + 1,)
            mu (torch.Tensor): output of encoder
                shape: (batch_size, n_feats, mel_timesteps)
            mask (torch.Tensor): output_mask
                shape: (batch_size, 1, mel_timesteps)
            spks (torch.Tensor, optional): speaker ids. Defaults to None.
                shape: (batch_size, spk_emb_dim)
            cond: Not used but kept for future purposes
        """
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]

        # I am storing this because I can later plot it by putting a debugger here and saving it to a file
        # Or in future might add like a return_all_steps flag
        sol = []
        if cond is None:
            cond = torch.zeros_like(mu[:, :80, 0])

        for step in range(1, len(t_span)):
            dphi_dt = self.estimator(x, mask, mu, t, spks, cond)
            # Classifier-Free Guidance inference introduced in VoiceBox
            if self.inference_cfg_rate > 0:
                cfg_dphi_dt = self.estimator(
                    x, mask,
                    torch.zeros_like(mu), t,
                    torch.zeros_like(spks) if spks is not None else None,
                    # cond if cond is not None else None
                    torch.zeros_like(mu[:, :80, 0])
                )
                dphi_dt = ((1.0 + self.inference_cfg_rate) * dphi_dt -
                        self.inference_cfg_rate * cfg_dphi_dt)

            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return sol[-1]

    def solve_euler_inpaint(self, z, t_span, mu, mask, spks, cond, inpainting_latent, inpainting_mask):
        """
        Fixed euler solver for ODEs with in-painting.
        
        Args:
            z (torch.Tensor): The initial random noise (x_0).
            t_span (torch.Tensor): Time steps for the ODE solve.
            mu (torch.Tensor): Encoder output.
            mask (torch.Tensor): Length mask.
            spks (torch.Tensor, optional): Speaker embeddings.
            cond: Not used.
            inpainting_latent (torch.Tensor): The ground truth data for known regions (x_1).
            inpainting_mask (torch.Tensor): Mask where '1' indicates a known region.
        """
        x = z.clone()  # Start with noise
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]
        sol = []

        if cond is None:
            cond = torch.zeros_like(mu[:, :80, 0])
        
        # Ensure inpainting_mask is boolean for torch.where
        inpainting_mask_bool = inpainting_mask.bool()

        for step in range(1, len(t_span)):
            # Standard estimation step
            dphi_dt = self.estimator(x, mask, mu, t, spks, cond)
            
            # Classifier-Free Guidance
            if self.inference_cfg_rate > 0:
                cfg_dphi_dt = self.estimator(
                    x, mask,
                    torch.zeros_like(mu), t,
                    torch.zeros_like(spks) if spks is not None else None,
                    # cond if cond is not None else None
                    torch.zeros_like(mu[:, :80, 0])
                )
                dphi_dt = ((1.0 + self.inference_cfg_rate) * dphi_dt -
                           self.inference_cfg_rate * cfg_dphi_dt)
            
            # Euler update to get the next state
            x_pred = x + dt * dphi_dt
            
            # Update time to match the state of x_pred
            t = t + dt
            
            # --- In-painting Step ---
            # Calculate the ground truth trajectory for the known parts at the current time `t`
            # x_t = (1-t)*x_0 + t*x_1  (where x_0=z, x_1=inpainting_latent)
            x_t_known = (1 - t) * z + t * inpainting_latent
            
            # Replace the predicted values in the known regions with the ground truth trajectory
            x = torch.where(inpainting_mask_bool, x_t_known, x_pred)

            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        
        return sol[-1]
