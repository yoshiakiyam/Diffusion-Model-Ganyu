import torch
import torch.nn as nn

import math

#from layers import UpBlock, DownBlock, SAWrapper, DoubleConv
from layers import UpBlock, DownBlock, SAWrapper, DoubleConv



class DiffusionModel(nn.Module):
    def __init__(self, in_size, img_channels, t_range, device):
        super().__init__()
         
        self.t_range = t_range
        self.in_size = in_size
        
        self.device = device

        bilinear = True
        factor = 2 if bilinear else 1
        
        self.inc = DoubleConv(img_channels, 64)
        self.down1 = DownBlock(64, 128)
        self.down2 = DownBlock(128, 256)
        self.down3 = DownBlock(256, 512)  
        self.down4 = DownBlock(512, 1024//factor)  
        
        self.up1 = UpBlock(1024, 512 // factor, bilinear)
        self.up2 = UpBlock(512, 256 // factor, bilinear)
        self.up3 = UpBlock(256, 128 // factor, bilinear)
        self.up4 = UpBlock(128, 64, bilinear)
        
        self.outc = nn.Conv2d(64, img_channels, kernel_size=1)
        self.sa1 = SAWrapper(256, 64)
        self.sa2 = SAWrapper(512, 16)
        self.sa3 = SAWrapper(256, 32)
        self.sa4 = SAWrapper(128, 64)
        

        
        
    def pos_encoding(self, t, channels, embed_size):
        inv_freq = 1.0 / (
            10000
            ** (torch.arange(0, channels, 2, device=self.device).float() / channels)
        )
   
        t = t.view(-1, 1).repeat(1, channels//2)
        #t.repeat(1, channels // 2) 
        
        pos_enc_a = torch.sin(t* inv_freq)
        pos_enc_b = torch.cos(t* inv_freq)
        pos_enc = torch.cat([pos_enc_a, pos_enc_b], dim=-1)
        pos_enc =  pos_enc.view(-1, channels, 1, 1).repeat(1, 1, embed_size, embed_size)
        

        
        
        return pos_enc
    
    
    
    def forward(self, x, t):
        """
        Model is U-Net with added positional encodings and self-attention layers.
        """
        
        #print(f"Shape of x: {x.shape}")
        
        #convert img dim to hidden dim(64)
        x1 = self.inc(x)
        #print(f"Shape of x1: {x1.shape}")

        #reduce dimentions
        x2 = self.down1(x1) + self.pos_encoding(t, 128, 128)
        #print(f"Shape of x2: {x2.shape}")

        x3 = self.down2(x2) + self.pos_encoding(t, 256, 64)
        #print(f"Shape of x3: {x3.shape}")
        x3 = self.sa1(x3)
        #print(f"Shape of x3: {x3.shape}")
        
        #reduce dimentions
        x4 = self.down3(x3) + self.pos_encoding(t, 512, 32)
        #print(f"Shape of x4: {x4.shape}")
        
        x5 = self.down4(x4)+ self.pos_encoding(t, 512, 16)
        #print(f"Shape of x5: {x5.shape}")
        x = self.sa2(x5)
        #print(f"Shape of x5: {x.shape}")
        
        #increase input and residual connection
        x = self.up1(x, x4) + self.pos_encoding(t, 256, 32) 
        #print(f"Shape of up1: {x.shape}")     
        x = self.sa3(x)
        #print(f"Shape of up1: {x.shape}")    
        
        x = self.up2(x, x3) + self.pos_encoding(t, 128, 64)
        #print(f"Shape of up2: {x.shape}")
        x = self.sa4(x)
        #print(f"Shape of up2: {x.shape}") 
           
        x = self.up3(x, x2) + self.pos_encoding(t, 64, 128)
        #print(f"Shape of up3: {x.shape}")
        
        x = self.up4(x, x1) + self.pos_encoding(t, 64, 256)
        #print(f"Shape of up4: {x.shape}")
        
        #final conv layer to convert to original image dim
        output = self.outc(x)
        
        #print(f'Output shape: {output.shape}')

        return output
    
    
    
if __name__ == '__main__':
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    diffusion_model = DiffusionModel(256,3,100,DEVICE).to(DEVICE)
    
    random_image = (torch.rand(1,3,256,256) * 2 -1).to(DEVICE)
    
    t = torch.randint(0, 100, (1,)).long().to(DEVICE)
    
    diffusion_model(random_image, t)