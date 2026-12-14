"""Paper 3: RA-WAEGAN-CCM-AES research framework.

Rate-aware wavelet autoencoder-GAN with residual-exact coding, a Chaotic Cat Map
byte permutation and AES-256-GCM authenticated encryption.

Security rests only on AES-256-GCM. The CNN/autoencoder/GAN shape the coded
representation; the integer DWT and residual give exact recovery; the Cat Map and
optional Logistic diffusion are reversible transforms evaluated as ablations.
"""
__version__ = "0.1.0"
