"""Third-party code vendored for TokTalk inference.

Only the modules required to rebuild the TokTalk flow-matching network are kept:

* ``cosyvoice/`` -- conditional flow-matching decoder adapted from
  `CosyVoice <https://github.com/FunAudioLLM/CosyVoice>`_ (Apache-2.0, see ``cosyvoice/LICENSE``).
* ``matcha/`` -- 1-D U-Net building blocks from
  `Matcha-TTS <https://github.com/shivammehta25/Matcha-TTS>`_ (MIT, see ``matcha/LICENSE``).

Local modifications: training-only code, unused model variants and GLM-4-Voice
helpers were removed, imports were made package-relative, and the global
``torch.manual_seed`` calls in ``ConditionalCFM`` were dropped so that sampling no
longer resets the process-wide RNG (TokTalk now draws noise from its own
``torch.Generator``).
"""
