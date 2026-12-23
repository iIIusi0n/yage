"""tekken v15 tokenization through mistral-common (mtp_tokenizer_api.md Part B)."""

from pathlib import Path

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


class Tokenizer:
    def __init__(self, tekken_json: str | Path) -> None:
        self._mistral = MistralTokenizer.from_file(str(tekken_json))
        self._tekken = self._mistral.instruct_tokenizer.tokenizer
        self.eos_id: int = self._tekken.eos_id

    def encode_raw(self, text: str) -> list[int]:
        """BOS + plain text, no chat template."""
        return self._tekken.encode(text, bos=True, eos=False)

    def encode_chat(self, text: str, reasoning_effort: str) -> list[int]:
        """One user turn in the v15 template: `<s>[MODEL_SETTINGS]{...}[/MODEL_SETTINGS][INST]text[/INST]`."""
        request = ChatCompletionRequest(messages=[UserMessage(content=text)], reasoning_effort=reasoning_effort)
        return self._mistral.encode_chat_completion(request).tokens

    def encode_chat_image(self, image, text: str, reasoning_effort: str) -> tuple[list[int], list]:
        """One user turn of an image and text; also the image's normalized pixels [3, H, W] (a list of one array)."""
        from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk

        content = [ImageChunk(image=image), TextChunk(text=text)]
        request = ChatCompletionRequest(messages=[UserMessage(content=content)], reasoning_effort=reasoning_effort)
        encoded = self._mistral.encode_chat_completion(request)
        return encoded.tokens, encoded.images

    def decode(self, tokens: list[int]) -> str:
        """Text with special tokens kept visible."""
        return self._tekken.decode(tokens, special_token_policy=SpecialTokenPolicy.KEEP)
