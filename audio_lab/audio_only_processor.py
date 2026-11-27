"""Reuse the pinned Omni audio processor without native video decoders."""
from types import SimpleNamespace


def load_audio_processor(path):
    from transformers.utils import import_utils
    if not hasattr(import_utils,'_torchvision_available'):
        raise RuntimeError('Omni 音频处理器需要已安装的固定版 legacy transformers。')
    import_utils._torchvision_available=False
    from transformers import Qwen2_5OmniProcessor,ProcessorMixin

    class AudioOnlyOmniProcessor(Qwen2_5OmniProcessor):
        attributes=['image_processor','feature_extractor','tokenizer']

        def __init__(self,image_processor=None,feature_extractor=None,tokenizer=None,chat_template=None):
            ProcessorMixin.__init__(self,image_processor,feature_extractor,tokenizer,chat_template=chat_template)
            # The original token-expansion method reads this scalar even when
            # no video tokens exist. No video processor is loaded or executed.
            self.video_processor=SimpleNamespace(merge_size=image_processor.merge_size)
            for name in ('image_token','audio_token','video_token','vision_bos_token',
                         'vision_eos_token','audio_bos_token','audio_eos_token'):
                setattr(self,name,getattr(tokenizer,name))

        def __call__(self,text=None,images=None,videos=None,audio=None,**kwargs):
            if images is not None or videos is not None:
                raise ValueError('此处理器只接受音频和文字，不接受图像或视频。')
            return super().__call__(text=text,audio=audio,**kwargs)

    return AudioOnlyOmniProcessor.from_pretrained(path,local_files_only=True,trust_remote_code=False)
