import torch
import torch.nn as nn


class DDPM(nn.Module):
    def __init__(self,
                 backward_model,
                 min_beta,
                 max_beta,
                 num_steps,
                 device):
        
        super().__init__()
        
        #model for removing the noise for backward process
        self.backward_model = backward_model
        
        self.num_steps = num_steps
        
        self.betas = torch.linspace(min_beta, max_beta, num_steps)
        self.sqrt_betas = torch.sqrt(self.betas)
        
        alphas = 1 - self.betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1-alpha_bars)
        self.sqrt_recipient_alpha = torch.sqrt(1.0/alphas)
        
        self.device = device
        
    @staticmethod
    def get_index_from_list(values, t, x_shape):
        batch_size = t.shape[0]
        """
        pick the values from vals
        according to the indices stored in `t`
        """
        result = values.gather(-1, t.cpu())

        return result.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)
    
    #forward process of diffusion model
    def generate_noisy_image(self, x_0, t):
        '''
        x_0 is the original image
        t is the timestep
        '''
        
        #Generate noise (epsilon)
        noise = torch.randn_like(x_0).to(self.device)
        
        #the value of sqrt of alphas at the particular timestep t
        sqrt_alphas_cumprod_t = self.get_index_from_list(self.sqrt_alpha_bars, t, x_0.shape)
        
        #the value of sqrt of 1-alpha at the particular timestep t
        sqrt_one_minus_alphas_cumprod_t = self.get_index_from_list(self.sqrt_one_minus_alpha_bars, t, x_0.shape)

        
        mean = sqrt_alphas_cumprod_t.to(self.device) * x_0.to(self.device)
        variance = sqrt_one_minus_alphas_cumprod_t.to(self.device) * noise
        
        # Generate the disturbed image
        disturbed_image = mean + variance
        
        return disturbed_image, noise
    
    def predict_noise(self,x_t,t):
        return self.backward_model(x_t,t)
    
    #backward process of the diffusion model
    def backward(self, x_t, t):

        
        # Get the values at the given timestep t
        betas_t = self.get_index_from_list(self.betas, t, x_t.shape)
        sqrt_betas_t = self.get_index_from_list(self.sqrt_betas,t,x_t.shape)
        sqrt_one_minus_alphas_bars_t = self.get_index_from_list(self.sqrt_one_minus_alpha_bars,t,x_t.shape)
        sqrt_recip_alphas_t = self.get_index_from_list(self.sqrt_recipient_alpha, t, x_t.shape)
        
        #noise prediction of the model
        noise_pred = self.backward_model(x_t,t)
        
        #image with noise removed based on the model's noise predcition
        x_t_minus_1 = sqrt_recip_alphas_t * (x_t - betas_t*noise_pred / sqrt_one_minus_alphas_bars_t)
        
        if t[0]==0:
            return x_t_minus_1
        
        else:
            #noise added for stochasity, diversity if we are not in the last step
            return (x_t_minus_1+ sqrt_betas_t*torch.randn_like(x_t)).clamp(-1.0,1.0)
        
    @torch.no_grad()
    def generate_sample_images(self, num,c, h, w):
        #random noise to start
        x_t = torch.randn((num, c,h,w)).to(self.device)
        
        #print(x_t.shape)
        
        #loop from max step to 0
        #to denoise image from noise to an image every step
        for t in range(self.num_steps-1, -1, -1):
            #tensor of t with size N
            timestep = torch.tensor([t]).repeat_interleave(num, dim=0).long().to(self.device)
            
            x_t = self.backward(x_t, timestep)
        
        # denormalize x_0 into 0 ~ 1 ranged values.
        #x_0 = torch.clamp(x_t, -1.0, 1.0)
        x_0 = (((x_t + 1)/2)*255).long()
        
        return x_0
        

