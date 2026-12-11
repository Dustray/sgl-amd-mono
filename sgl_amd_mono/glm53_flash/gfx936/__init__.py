"""GLM-5.3-Flash gfx936 bring-up for the original block-FP8 checkpoint.

This backend is deliberately separate from gfx950's Quark/MXFP4 implementation.
The component verifier is tools/verify_glm53_flash_gfx936.py. It does not register
a serving route: the installed SGLang still needs GLM5Next and KPool support.
"""
