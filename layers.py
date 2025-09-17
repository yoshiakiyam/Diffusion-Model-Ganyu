import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionCalculation(nn.Module):
    def __init__(self, h_size):
        
        super(AttentionCalculation,self).__init__()
        
        self.h_size = h_size
        self.multiHeadAttention = nn.MultiheadAttention(h_size,4,batch_first=True)
        
        self.layer_norm  = nn.LayerNorm([h_size])
        
        self.ffs = nn.Sequential(
            
                nn.LayerNorm([h_size]),
                nn.Linear(h_size,h_size),
                nn.GELU(),
                nn.Linear(h_size,h_size),
            
        )
        
    def forward(self,x):
        x_ln = self.layer_norm(x)
        
        attention_value, _ = self.multiHeadAttention(x_ln,x_ln,x_ln)
        
        attention_value = attention_value+x
        
        attention_value = self.ffs(attention_value) + attention_value
        
        return attention_value
    
class SAWrapper(nn.Module):
    def __init__(self, h_size, num_s):
        
        super(SAWrapper, self).__init__()
        
        #self.attention = nn.Sequential(*[AttentionCalculation(h_size) for _ in range(1)])
        self.attention = nn.Sequential(AttentionCalculation(h_size))
        self.num_s = num_s
        self.h_size = h_size
        
    def forward(self, x):
        #reshaped to batchsize, h_size, num_s*num_s
        x = x.view(-1, self.h_size, self.num_s * self.num_s).swapaxes(1, 2)
        
        #apply attention calculation
        x = self.attention(x)
        
        #reshaped back to original shape
        x = x.swapaxes(2, 1).view(-1, self.h_size, self.num_s, self.num_s)
        return x
        
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels = None, is_residual = False):
        
        super().__init__()
        
        self.is_residual = is_residual
        
        if not mid_channels:
            mid_channels = out_channels
            
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3,padding=1, bias = False    ),
            nn.GroupNorm(1,mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3,padding=1, bias = False    ),
            nn.GroupNorm(1,out_channels),         
            
        )
        
    def forward(self, x):
        if self.is_residual:
            return F.gelu(self.double_conv(x)+x)
        
        else:
            return self.double_conv(x)
        
        
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels,in_channels, is_residual=True),
            DoubleConv(in_channels,out_channels)
            
            
        )
        
    def forward(self,x):
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = nn.Sequential(
               DoubleConv(in_channels, in_channels, is_residual=True),
            )
            
            
            self.conv2 = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = nn.Sequential(
               DoubleConv(in_channels, in_channels, is_residual=True),
            )
            self.conv2 = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        #pad the smaller image to match dimentions
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        x = self.conv(x)
        x = self.conv2(x)
        return x



if __name__ == "__main__":
    sa1 = SAWrapper(256, 8)
    down = DownBlock(64,128)
    up = UpBlock(512, 256//2, True)