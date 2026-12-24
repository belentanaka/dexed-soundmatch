import auraloss
import torch

def mrstft_loss(audio1, audio2, sample_rate=44100):
    tensor1 = torch.from_numpy(audio1).view(1, 1, len(audio1))
    tensor2 = torch.from_numpy(audio2).view(1, 1, len(audio2))
    mrstft = auraloss.freq.MultiResolutionSTFTLoss(sample_rate=sample_rate)
    return mrstft(tensor1, tensor2)